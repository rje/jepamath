"""Factor foreground and grouping with fixed learned query and reference encoders."""

import argparse, json
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from torch.nn.utils.rnn import pad_sequence
from appearance.frames import view
from instance_discovery.detect import frame_grid, match
from inventory_static.model import read
from learned_contributions.evaluate import draws
from learned_contributions.model import Contributions
from metric_geometry.score import squared_margin
from motion_grouping.analyze import describe
from palette_transfer.components import masks
from pixel_detail.completion_data import load_detectors
from pixel_detail.completion_eval import load_head
from pixel_detail.transfer_sets import files, scene_partitions
from quantity_material.analyze import outcomes
from set_comparison.train import region_features


def assign(foreground, regions):
    if not len(regions) or not foreground.any():
        return np.zeros((0, *foreground.shape), bool)
    which = np.argmin([distance_transform_edt(~r) for r in regions], axis=0)
    result = (np.arange(len(regions))[:, None, None] == which) & foreground
    result = result[result.any((1, 2))]
    assert np.array_equal(result.sum(0), foreground)
    return result


def partitions(model, truth):
    fg = model.any(0)
    ref = truth.any(0)
    return dict(
        original=model,
        resplit=masks(fg, True),
        connected=masks(fg, False),
        verified_foreground=assign(ref, model),
        verified_groups=assign(fg, truth),
        verified=truth,
    )


@torch.inference_mode()
def cache(root, cell):
    home = root.parent
    paths = [p for c, p, _ in files(home, "edit") if c == cell]
    nets = [load_detectors(home, s) for s in (0, 1)]
    detectors = [
        load_head(home / "mask-completion/results", s, "appearance") for s in (0, 1)
    ]
    heads = []
    for s in (0, 1):
        h = Contributions("linear1")
        h.load_state_dict(
            torch.load(
                home / "grounded-fit/results" / f"linear1-supported-{s}.pt",
                map_location="cpu",
                weights_only=True,
            )
        )
        heads.append(h)
    values = {}
    rec = {}
    for i, path in enumerate(paths):
        owner = (cell + i // 2) % 2
        with np.load(path) as z:
            frames = np.concatenate(
                [z[k].reshape(-1, 128, 128, 3) for k in ("query", "bank")]
            )
            keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
            truth = [
                masks(p, False)
                for p in (
                    (np.abs(frames.astype(np.int16) - z["empty"]).max(-1) > 10) & keep
                )
            ]
            assert list(map(len, truth)) == [5, 5, 6] * 2 + [5, 6] * 5
            grid, preds = scene_partitions(frames, z, nets[owner], detectors[owner])
            alt = frame_grid(view(frames, "gray"), z, nets[1 - owner][0])
            parts = [partitions(p, t) for p, t in zip(preds, truth, strict=True)]
            for arm in parts[0]:
                regs = [d[arm] for d in parts]
                rec.setdefault(arm, []).append(
                    [
                        (
                            len(p) == len(t) and match(p, t) == len(t),
                            len(p),
                            int(np.count_nonzero(p.any(0) ^ o.any(0))),
                        )
                        for p, t, o in zip(regs, truth, preds, strict=True)
                    ]
                )
                for s, g in ((owner, grid), (1 - owner, alt)):
                    vecs = region_features(g, regs)
                    x = pad_sequence(vecs, batch_first=True)
                    v = (
                        torch.arange(x.shape[1])
                        < torch.tensor([len(q) for q in vecs])[:, None]
                    )
                    values.setdefault(f"{s}_{arm}", []).append(
                        heads[s](x, v).double().numpy()
                    )
    np.savez_compressed(
        root / f"cell-{cell}.npz", ids=[int(p.stem) for p in paths], **rec, **values
    )
    print(cell, len(paths), flush=True)


def evaluate(root):
    home = root.parent
    joined = {}
    for c in range(4):
        with np.load(root / f"cell-{c}.npz") as z:
            for k in z.files:
                joined.setdefault(k, []).append(z[k])
    a = {k: np.concatenate(v) for k, v in joined.items()}
    rd = draws(4, 16, 302761)
    stat = lambda v: describe(v.reshape(64, -1).mean(1), rd)
    arms = [
        "original",
        "resplit",
        "connected",
        "verified_foreground",
        "verified_groups",
        "verified",
    ]
    data = {}
    decisions = {}
    triggers = []
    for s in (0, 1):
        d = data[s] = {}
        base = None
        for arm in arms:
            e = torch.from_numpy(a[f"{s}_{arm}"])
            m = squared_margin(
                e[:, :6].reshape(128, 2, 3, 1),
                e[np.arange(128) ^ 1, 6:].reshape(128, 5, 2, 1),
            ).numpy()
            sc = outcomes(m)
            if arm in ("original", "verified"):
                f = "detected" if arm == "original" else "verified"
                with np.load(home / "scalar-partitions/grounded-fit.npz") as z:
                    ref = z[f"{s}_supported_{f}_{f}"]
                    assert np.array_equal(z["ids"], a["ids"]) and np.array_equal(
                        np.sign(m), np.sign(ref)
                    )
            if base is None:
                base = sc
            exact = a[arm][:, :, 0]
            orig = a["original"][:, :, 0]
            d[arm] = obj = dict(
                rates={k: stat(sc[k]) for k in ("both", "enlarged_five", "added_six")},
                effects={
                    k: stat(sc[k] - base[k])
                    for k in ("both", "enlarged_five", "added_six")
                },
                complete=stat(exact),
                complete_gain=stat(exact - orig),
                union_changed_images=int((a[arm][:, :, 2] != 0).sum()),
                answers_changed=int(
                    ((m > 0) != (decisions.get(f"{s}_original", m) > 0)).sum()
                ),
            )
            if arm == "resplit":
                effect = obj["effects"]
                triggers.append(
                    effect["both"][0] >= 0.05
                    and effect["both"][1] > 0
                    and obj["complete_gain"][1] > 0
                    and all(
                        effect[k][1] > -0.05 for k in ("enlarged_five", "added_six")
                    )
                )
            decisions[f"{s}_{arm}"] = m
    out = dict(systems=data, confirm=all(triggers))
    (root / "summary.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )
    np.savez_compressed(root / "decisions.npz", ids=a["ids"], **decisions)
    print(
        out["confirm"],
        [
            {k: round(d["rates"]["both"][0], 3) for k, d in v.items()}
            for v in data.values()
        ],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--cell", type=int)
    a = p.parse_args()
    if a.cell is None:
        evaluate(a.root)
    else:
        cache(a.root, a.cell)
