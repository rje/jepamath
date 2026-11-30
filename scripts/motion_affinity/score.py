"""Score original and affinity-constructed partitions with identical frozen quantity heads."""

import argparse, json
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from appearance.frames import view
from cross_movie.lesson import load_data
from instance_discovery.detect import frame_grid, match
from inventory_static.model import read
from learned_contributions.evaluate import draws
from learned_contributions.model import Contributions
from learned_contributions.support_score import rows, supported
from learned_contributions.terminal_score import scores
from metric_geometry.score import squared_margin
from motion_affinity.data import label_map
from motion_affinity.graph import group
from motion_affinity.model import Affinity
from motion_grouping.analyze import describe
from palette_transfer.components import masks
from pixel_detail.completion_data import load_detectors
from pixel_detail.completion_eval import load_head
from pixel_detail.transfer_sets import files, scene_partitions
from quantity_material.analyze import outcomes
from set_comparison.train import region_features


def pictures(home, cell, kind):
    if kind == "edit":
        for i, p in enumerate(path for c, path, _ in files(home, "edit") if c == cell):
            with np.load(p) as z:
                ims = np.concatenate(
                    [z[k].reshape(-1, 128, 128, 3) for k in ("query", "bank")]
                )
                yield int(p.stem), (cell + i // 2) % 2, ims, z
    else:
        folder = home / "paired-emptying/validation" / f"cell-{cell}"
        for i, r in enumerate(read(folder / "manifest.json")["rows"]):
            if r["initial"] <= 2:
                continue
            with np.load(folder / f"{r['seed']}.npz") as z:
                yield r["seed"], (cell + i // 4) % 2, z["frames"][::9][-3:], z


@torch.inference_mode()
def run(root, cell, preflight):
    home = root.parent
    nets = [load_detectors(home, s) for s in (0, 1)]
    det = [load_head(home / "mask-completion/results", s, "appearance") for s in (0, 1)]
    gates = [{}, {}]
    heads = []
    for s in (0, 1):
        if not preflight:
            for arm in ("structure", "shuffled", "visual"):
                h = Affinity()
                h.load_state_dict(
                    torch.load(
                        root / "results" / f"{arm}-{s}.pt",
                        map_location="cpu",
                        weights_only=True,
                    )
                )
                gates[s][arm] = h
        h = Contributions("linear1")
        h.load_state_dict(
            torch.load(
                home / "grounded-fit/results" / f"linear1-supported-{s}.pt",
                map_location="cpu",
                weights_only=True,
            )
        )
        heads.append(h)
    for kind in ("edit", "terminal"):
        ids = []
        stats = {}
        emb = {}
        for sid, own, ims, z in pictures(home, cell, kind):
            ids.append(sid)
            g, regs = scene_partitions(ims, z, nets[own], det[own])
            alt = frame_grid(view(ims, "gray"), z, nets[1 - own][0])
            keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
            truth = [
                masks(v, False)
                for v in (
                    (np.abs(ims.astype(np.int16) - z["empty"]).max(-1) > 10) & keep
                )
            ]
            parts = [
                dict(original=p, **group(im, label_map(p), gates[own]))
                for im, p in zip(ims, regs, strict=True)
            ]
            for arm in parts[0]:
                masks_arm = [m[arm] for m in parts]
                stats.setdefault(arm, []).append(
                    [
                        int(len(p) == len(t) and match(p, t) == len(t))
                        for p, t in zip(masks_arm, truth, strict=True)
                    ]
                )
                for s, grid in ((own, g), (1 - own, alt)):
                    vecs = region_features(grid, masks_arm)
                    x = pad_sequence(vecs, batch_first=True)
                    v = (
                        torch.arange(x.shape[1])
                        < torch.tensor([len(l) for l in vecs])[:, None]
                    )
                    emb.setdefault(f"{s}_{arm}", []).append(
                        heads[s](x, v).double().numpy()
                    )
        dest = root / ("preflight" if preflight else "scored")
        dest.mkdir(exist_ok=True)
        np.savez_compressed(dest / f"{kind}-{cell}.npz", ids=ids, **emb, **stats)


def collect(root, kind):
    d = {}
    for c in range(4):
        with np.load(root / f"{kind}-{c}.npz") as z:
            for k in z.files:
                d.setdefault(k, []).append(z[k])
    return {k: np.concatenate(v) for k, v in d.items()}


def summarize(root, preflight):
    home = root.parent
    path = root / ("preflight" if preflight else "scored")
    e = collect(path, "edit")
    t = collect(path, "terminal")
    ed = draws(4, 16, 302761)
    td = draws(4, 48, 350211)
    stat = lambda a: describe(a.reshape(64, -1).mean(1), ed)
    fit = rows(home / "departure-regions", "fit")
    truth = np.array([2, 1, 0])
    result = {}
    triggers = []
    arms = (
        ["original", "membership"]
        if preflight
        else ["original", "membership", "structure", "shuffled", "visual"]
    )
    for s in (0, 1):
        fx, fv, _, ids = load_data(home / "paired-common/fit", s, "cpu")
        assert np.array_equal(ids, [r["seed"] for r in fit])
        v = supported(
            fv, [[(np.asarray(r["overlap"]).sum(1) > 0).tolist()] for r in fit]
        )
        net = Contributions("linear1")
        net.load_state_dict(
            torch.load(
                home / "grounded-fit/results" / f"linear1-supported-{s}.pt",
                map_location="cpu",
                weights_only=True,
            )
        )
        with torch.no_grad():
            mu = float(net.proj(net.object_net(fx[v]) - net.origin).double().mean())
        sys = result[s] = {}
        rates = {}
        seqs = {}
        for arm in arms:
            a = torch.from_numpy(e[f"{s}_{arm}"])
            m = squared_margin(
                a[:, :6].reshape(128, 2, 3, 1),
                a[np.arange(128) ^ 1, 6:].reshape(128, 5, 2, 1),
            ).numpy()
            if arm == "original":
                with np.load(home / "grounded-fit/choices.npz") as z:
                    assert np.array_equal(z["ids"], e["ids"]) and np.array_equal(
                        np.sign(m), np.sign(z[f"{s}_linear1_supported"])
                    )
            sc = rates[arm] = outcomes(m)
            vals = t[f"{s}_{arm}"][..., 0] / mu
            dist = (vals[:, :, None] - truth[None, None, :]) ** 2
            near = dist == dist.min(-1, keepdims=True)
            seqs[arm] = (near[:, np.arange(3), np.arange(3)] / near.sum(-1)).prod(1)
            tr = scores(vals, td)
            if arm == "original":
                assert np.isclose(
                    tr["absolute"]["sequence"][0],
                    read(home / "terminal-stocks/grounded-fit.json")[str(s)][
                        "detected"
                    ]["absolute"]["sequence"][0],
                )
            sys[arm] = dict(
                rates={k: stat(sc[k]) for k in ("both", "enlarged_five", "added_six")},
                complete=stat(e[arm]),
                term=tr["absolute"]["sequence"],
            )
        if not preflight:
            effects = {
                ctrl: {
                    k: stat(rates["visual"][k] - rates[ctrl][k])
                    for k in ("both", "enlarged_five", "added_six")
                }
                for ctrl in ("original", "structure", "shuffled")
            }
            obj = sys["visual"]
            obj["effects"] = effects
            obj["complete_gain"] = stat(e["visual"] - e["original"])
            obj["term_gain"] = describe(seqs["visual"] - seqs["original"], td)
            triggers.append(
                all(
                    effects[k]["both"][0] >= 0.05 and effects[k]["both"][1] > 0
                    for k in ("structure", "original")
                )
                and effects["shuffled"]["both"][1] > 0
                and obj["complete_gain"][1] > 0
                and obj["term_gain"][1] > -0.05
                and all(
                    effects["original"][k][1] > -0.05
                    for k in ("enlarged_five", "added_six")
                )
            )
    out = dict(systems=result, confirm=bool(triggers) and all(triggers))
    (path / "summary.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )
    print(
        [(k, [v[a]["rates"]["both"][0] for a in arms]) for k, v in result.items()],
        out["confirm"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--cell", type=int)
    p.add_argument("--preflight", action="store_true")
    a = p.parse_args()
    if a.cell is None:
        summarize(a.root, a.preflight)
    else:
        run(a.root, a.cell, a.preflight)
