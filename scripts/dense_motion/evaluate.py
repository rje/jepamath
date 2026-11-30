"""Evaluate ordinary and motion-derived partitions with the identical frozen quantity head."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from appearance.frames import view
from dense_motion.data import window
from dense_motion.model import DenseMotion, OFFSETS, apply_moments, slices
from instance_discovery.detect import frame_grid, match
from inventory_static.model import read
from learned_contributions.departures import footprints
from learned_contributions.evaluate import draws
from metric_geometry.score import squared_margin
from motion_affinity.data import label_map
from motion_affinity.graph import components, group
from motion_affinity.score import collect, pictures
from motion_affinity.terminal_confirm import FrozenModels, rate
from motion_grouping.analyze import describe
from palette_transfer.components import masks
from pixel_detail.transfer_sets import scene_partitions
from quantity_material.analyze import outcomes
from set_comparison.train import region_features


def partition(logits, keep):
    fg = (logits[0] >= 0) & keep
    src = []
    dst = []
    for i, (dy, dx) in enumerate(OFFSETS, 1):
        a, b = slices(dy, dx)
        ys, xs = np.where(fg[a] & fg[b] & (logits[i][a] >= 0))
        xs += max(-dx, 0)
        src.append(ys * fg.shape[1] + xs)
        dst.append((ys + dy) * fg.shape[1] + xs + dx)
    return components(fg, np.concatenate(src), np.concatenate(dst)), masks(fg, False)


def examples(home, c, kind):
    if kind == "edit":
        for sid, own, ims, z in pictures(home, c, "edit"):
            keep = window(z)
            truth = [
                masks(m, False)
                for m in ((abs(ims.astype(np.int16) - z["empty"]).max(-1) > 10) & keep)
            ]
            yield sid, own, ims, z, truth
    else:
        folder = home / "terminal-confirm/movies" / f"cell-{c}"
        for i, r in enumerate(read(folder / "manifest.json")["rows"]):
            if r["initial"] > 2:
                with np.load(folder / f"{r['seed']}.npz") as z:
                    frames = z["frames"]
                    f = footprints(frames)
                    yield r["seed"], (c + i // 4) % 2, frames[::9][-3:], z, [
                        f[-2:],
                        f[-1:],
                        f[:0],
                    ]


def load(root, s, arm):
    state = torch.load(
        root / "results" / f"{arm}-{s}.pt", map_location="cpu", weights_only=True
    )
    net = DenseMotion(local=state.get("pixel_group_norm") is True)
    if "pixel_group_norm" in state:
        net.load_state_dict(state["weights"])
    elif "group_moments" in state:
        net.load_state_dict(state["weights"])
        apply_moments(net, state["group_moments"])
    else:
        net.load_state_dict(state)
    return net.eval()


@torch.inference_mode()
def cache(root, c, baseline, arms=("wide", "supp")):
    models = FrozenModels(root.parent)
    for s in (0, 1):
        dense = {} if baseline else {arm: load(root, s, arm) for arm in arms}
        for kind in ("edit", "terminal"):
            ids = []
            owners = []
            out = {}
            for sid, own, ims, z, truth in examples(root.parent, c, kind):
                ids.append(sid)
                owners.append(own)
                if baseline:
                    grid, regs = scene_partitions(ims, z, models.nets[s], models.det[s])
                    parts = {
                        "old": [
                            group(
                                im,
                                label_map(reg),
                                {"visual": models.gates[s]["visual"]},
                            )["visual"]
                            for im, reg in zip(ims, regs, strict=True)
                        ]
                    }
                else:
                    grid = frame_grid(view(ims, "gray"), z, models.nets[s][0])
                    parts = {}
                    for arm, h in dense.items():
                        log = h(torch.from_numpy(ims.copy())).numpy()
                        links, plain = zip(
                            *(partition(v, window(z)) for v in log), strict=True
                        )
                        parts[arm] = links
                        parts[arm + "_fg"] = plain
                for arm, ms in parts.items():
                    vec = region_features(grid, ms)
                    x = pad_sequence(vec, batch_first=True)
                    valid = (
                        torch.arange(x.shape[1])
                        < torch.tensor([len(y) for y in vec])[:, None]
                    )
                    pred = models.heads[s](x, valid)[:, 0].double().numpy()
                    complete = [
                        int(len(m) == len(t) and match(m, t) == len(t))
                        for m, t in zip(ms, truth, strict=True)
                    ]
                    for k, v in (
                        ("scalar", pred),
                        ("complete", complete),
                        ("tally", [len(m) for m in ms]),
                    ):
                        out.setdefault(arm + "_" + k, []).append(v)
            dst = root / ("baseline" if baseline else "eval") / str(s)
            dst.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(dst / f"{kind}-{c}.npz", ids=ids, owners=owners, **out)


def summarize(root, arms=("wide", "supp")):
    control, primary = arms
    results = {}
    passed = []
    supplement = []
    for s in (0, 1):

        def combined(kind):
            a = collect(root / "baseline" / str(s), kind)
            b = collect(root / "eval" / str(s), kind)
            assert np.array_equal(a["ids"], b["ids"]) and np.array_equal(
                a["owners"], b["owners"]
            )
            return a | b

        e, t = combined("edit"), combined("terminal")
        prev = collect(root.parent / "affinity-trace", "edit")
        use = e["owners"] == s
        assert np.array_equal(e["ids"], prev["ids"])
        np.testing.assert_allclose(
            e["old_scalar"][use], prev[f"{s}_visual"][use, :, 0], atol=2e-6, rtol=1e-5
        )
        prev = collect(root.parent / "terminal-confirm", "out")
        use = t["owners"] == s
        assert np.array_equal(t["ids"], prev["ids"])
        np.testing.assert_allclose(
            t["old_scalar"][use], prev[f"{s}_visual"][use], atol=2e-6, rtol=1e-5
        )
        unit = read(root.parent / "terminal-confirm/screen.json")["units"][str(s)]
        rd = draws(4, 16, 302761)
        td = draws(4, 96, 364911)

        def stat(x):
            return describe(x.reshape(64, -1).mean(1), rd)

        raw = {}
        out = results[s] = {}
        for arm in ("old", control, primary, control + "_fg", primary + "_fg"):

            def calc(val):
                v = torch.from_numpy(val.astype(float))
                return outcomes(
                    squared_margin(
                        v[:, :6].reshape(128, 2, 3, 1),
                        v[np.arange(128) ^ 1, 6:].reshape(128, 5, 2, 1),
                    ).numpy()
                )

            r = calc(e[arm + "_scalar"])
            r["complete"] = e[arm + "_complete"]
            r["term"] = rate(t[arm + "_scalar"] / unit)["absolute"]
            raw[arm] = r
            out[arm] = {
                k: stat(r[k])
                for k in ("both", "enlarged_five", "added_six", "complete")
            }
            out[arm]["tally_both"] = stat(calc(e[arm + "_tally"])["both"])
            out[arm]["terminal"] = describe(r["term"], td)

        def compare(ctrl):
            a, b = raw[primary], raw[ctrl]
            return {
                k: stat(a[k] - b[k])
                for k in ("both", "enlarged_five", "added_six", "complete")
            } | {"term": describe(a["term"] - b["term"], td)}

        main = out["against_old"] = compare("old")
        mix = out["against_" + control] = compare(control)
        passed.append(
            main["both"][0] >= 0.05
            and main["both"][1] > 0
            and main["complete"][1] > 0
            and min(main["enlarged_five"][1], main["added_six"][1], main["term"][1])
            > -0.05
            and out[primary]["terminal"][0] >= 0.9
        )
        supplement.append(mix["both"][0] >= 0.03 and mix["both"][1] > 0)
    result = dict(
        systems=results, confirm=all(passed), supplement_benefit=all(supplement)
    )
    (root / "summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(
        result["confirm"],
        result["supplement_benefit"],
        [(s, r[primary]["both"]) for s, r in results.items()],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--cell", type=int)
    p.add_argument("--baseline", action="store_true")
    p.add_argument("--thin", action="store_true")
    a = p.parse_args()
    arms = ("compact", "thin") if a.thin else ("wide", "supp")
    if a.cell is None:
        summarize(a.root, arms)
    else:
        cache(a.root, a.cell, a.baseline, arms)
