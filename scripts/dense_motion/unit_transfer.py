"""Evaluate direct unit changes and attribute verified-mask shifts to objects and context."""

import argparse, json
from pathlib import Path
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from appearance.frames import view
from dense_motion.data import window
from instance_discovery.detect import frame_grid
from inventory_static.model import read
from learned_contributions.evaluate import draws
from motion_affinity.score import collect, pictures
from motion_affinity.terminal_confirm import FrozenModels
from motion_grouping.analyze import describe
from palette_transfer.components import masks
from set_comparison.train import region_features


def assign(before, after):
    a = before.reshape(len(before), -1).astype(float)
    b = after.reshape(len(after), -1).astype(float)
    shared = a @ b.T
    iou = shared / (a.sum(1)[:, None] + b.sum(1) - shared)
    i, j = linear_sum_assignment(-iou)
    assert np.array_equal(i, np.arange(len(before)))
    return j, iou[i, j]


@torch.inference_mode()
def cache(root, c):
    model = FrozenModels(root.parent)
    data = {}
    units = read(root.parent / "terminal-confirm/screen.json")["units"]
    for sid, _, ims, z in pictures(root.parent, c, "edit"):
        ims = ims[:6]
        keep = window(z)
        t = [
            masks(m, False)
            for m in ((abs(ims.astype(np.int16) - z["empty"]).max(-1) > 10) & keep)
        ]
        for s in (0, 1):
            grid = frame_grid(view(ims, "gray"), z, model.nets[s][0])
            vec = region_features(grid, t)
            head = model.heads[s]
            parts = [
                (
                    head.proj(head.object_net(v) - head.origin)[:, 0].double()
                    / units[str(s)]
                ).numpy()
                for v in vec
            ]
            for j in (0, 3):
                p, g, a = t[j : j + 3]
                v, w, y = parts[j : j + 3]
                gidx, giou = assign(p, g)
                aidx, aiou = assign(p, a)
                focal = giou.argmin()
                (extra,) = np.setdiff1d(np.arange(6), aidx)
                okay = (
                    (np.delete(giou, focal) > 0.95).all()
                    and (aiou > 0.95).all()
                    and giou[focal] < 0.95
                )
                grow = w[gidx] - v
                added = y[extra]
                terms = [
                    grow[focal],
                    grow.sum() - grow[focal],
                    added,
                    (y[aidx] - v).sum(),
                ]
                totals = [v.sum(), w.sum(), y.sum()]
                np.testing.assert_allclose(
                    [sum(terms[:2]), sum(terms[2:])],
                    np.subtract(totals[1:], totals[0]),
                    atol=1e-6,
                )
                data.setdefault(f"{s}_totals", []).append(totals)
                data.setdefault(f"{s}_terms", []).append(terms)
                data.setdefault(f"{s}_ok", []).append(okay)
    np.savez_compressed(root / f"unit-{c}.npz", **data)


def direct_scores(v, stat):
    delta = v[:, 1:] - v[:, :1]
    ok = abs(delta - np.array([0, 1])) < 0.5
    return dict(
        full_stock=stat((abs(v - [5, 5, 6]) < 0.5).all(1)),
        before_five=stat(abs(v[:, 0] - 5) < 0.5),
        grown_five=stat(abs(v[:, 1] - 5) < 0.5),
        added_six=stat(abs(v[:, 2] - 6) < 0.5),
        both=stat(ok.all(1)),
        resize=stat(ok[:, 0]),
        one_more=stat(ok[:, 1]),
        mean_change=[stat(a) for a in delta.T],
        q10_q50_q90=np.quantile(delta, [0.1, 0.5, 0.9], axis=0).tolist(),
    )


def summarize(root):
    home = root.parent
    data = collect(root, "unit")
    rr = collect(home / "foreground-recovery", "edit")
    units = read(home / "terminal-confirm/screen.json")["units"]
    rd = draws(4, 16, 302761)

    def stat(v):
        return describe(v.reshape(64, -1).mean(1), rd)

    out = {}
    for s in (0, 1):
        e = collect(home / "thin-motion/eval" / str(s), "edit")
        assert np.array_equal(e["ids"], rr["ids"])
        vals = e["thin_scalar"][:, :6].reshape(-1, 3) / units[str(s)]
        tally = e["thin_tally"][:, :6].reshape(-1, 3)
        ref = data[f"{s}_totals"]
        np.testing.assert_allclose(
            ref,
            rr[f"{s}_verified"][:, :6, 0].reshape(-1, 3) / units[str(s)],
            atol=1e-4,
            rtol=1e-5,
        )
        res = out[s] = {}
        for arm, v in (("model", vals), ("tally", tally), ("verified", ref)):
            res[arm] = direct_scores(v, stat)
        ok = data[f"{s}_ok"]
        terms = data[f"{s}_terms"][ok]
        res["decomposition"] = dict(
            identifiable=int(ok.sum()),
            total=len(ok),
            mean=terms.mean(0).tolist(),
            mean_abs_unit_error=np.abs(terms - [0, 0, 1, 0]).mean(0).tolist(),
        )
    (root / "summary.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )
    for s, d in out.items():
        print(
            s,
            d["model"]["both"],
            d["model"]["full_stock"],
            d["decomposition"],
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--cell", type=int)
    a = p.parse_args()
    if a.cell is None:
        summarize(a.root)
    else:
        cache(a.root, a.cell)
