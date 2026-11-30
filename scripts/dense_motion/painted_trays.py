"""Cross object and tray paints in matched whole-image two-tray scenes."""

import argparse
from pathlib import Path
from collections import Counter
import json
import numpy as np
import torch
from appearance.frames import view
from dense_motion.evaluate import load, partition
from dense_motion.profile_transfer import matched
from dense_motion.two_trays import capture, setup
from instance_discovery.detect import frame_grid
from inventory_material.exact import render_stocks
from inventory_static.render import Reject
from learned_contributions.evaluate import draws
from motion_grouping.analyze import describe
from motion_affinity.terminal_confirm import FrozenModels
from set_comparison.train import region_features

PALETTES = ("original", "object", "trays", "both")
TRAYS = ((0.52, 0.17, 0.12, 1.0), (0.10, 0.39, 0.42, 1.0))
ARMS = {
    "paint": "paint-diversity",
    "full_close": "background-motion",
    "fixed": "fixed-norm",
    "local_close": "local-norm",
}


def make(sid, c, rank):
    shape = ("box", "cylinder")[rank % 2]
    base, parts = setup(sid, c, 4, shape)
    ims = []
    truth = []
    blanks = []
    for p in PALETTES:
        color = (
            (0.70, 0.65, 0.98, 1.0)
            if p in ("object", "both")
            else (0.95, 0.54, 0.12, 1.0)
        )
        sc = base.scene
        if p in ("trays", "both"):
            sc = sc.model_copy(
                update={
                    name: getattr(sc, name).model_copy(
                        update={"color": TRAYS[(rank // 2 + j) % 2]}
                    )
                    for j, name in enumerate(("box", "hopper"))
                }
            )
        b = base.model_copy(
            update={
                "scene": sc,
                "objects": [
                    o.model_copy(update={"color": color}) for o in base.objects
                ],
            }
        )
        e = render_stocks(b, 0.018, [[]], shape)[0][0]
        im, t = capture(b, parts, ["box", "hopper", "box", "hopper"], shape)
        if (
            (t.sum((1, 2)) < 12).any()
            or (t.sum(0) > 1).any()
            or t[:, [0, -1], :].any()
            or t[:, :, [0, -1]].any()
            or not np.array_equal(t.any(0), abs(im.astype(np.int16) - e).max(-1) > 10)
        ):
            raise Reject("unresolved removal")
        ims.append(im)
        truth.append(t)
        blanks.append(e)
    assert np.array_equal(blanks[0], blanks[1]) and np.array_equal(blanks[2], blanks[3])
    assert not np.array_equal(blanks[0], blanks[2]) and not np.array_equal(
        ims[0], ims[1]
    )
    return dict(ims=ims, truth=truth, blanks=blanks)


def render(root, c, *, ranks=16, stream=379):
    f = root / f"cell-{c}"
    f.mkdir(parents=True, exist_ok=True)
    ids = []
    bad = Counter()
    for rank in range(ranks):
        for attempt in range(300):
            sid = stream * 1_000_000 + c * 200_000 + rank * 1000 + attempt
            try:
                z = make(sid, c, rank)
            except Reject as exc:
                bad[str(exc)] += 1
                continue
            break
        else:
            raise RuntimeError((c, rank, bad))
        ids.append(sid)
        np.savez_compressed(f / f"{sid}.npz", **z)
    (f / "manifest.json").write_text(
        json.dumps(dict(ids=ids, rejected=dict(bad))) + "\n"
    )


@torch.inference_mode()
def score(root, c, source, studies, prefix="out"):
    home = root.parent
    f = source / f"cell-{c}"
    model = FrozenModels(home)
    nets = {(s, a): load(r, s, a) for s in (0, 1) for a, r in studies.items()}
    with np.load(home / "stock-invariance/results/directions.npz") as z:
        weights = {k: v for k, v in z.items()}
    full = np.ones((128, 128), bool)
    info = dict(box=np.ones((16, 16), bool), hopper=~full, ring=full)
    data = {}
    for sid in json.loads((f / "manifest.json").read_text())["ids"]:
        with np.load(f / f"{sid}.npz") as saved:
            z = {k: v for k, v in saved.items()}
        ims = np.concatenate([z["ims"], z["blanks"]])
        for s in (0, 1):
            grid = frame_grid(view(ims, "gray"), info, model.nets[s][0])
            h = model.heads[s]
            for arm in (*studies, "verified"):
                ms = (
                    list(z["truth"]) + [np.empty((0, 128, 128), bool)] * 4
                    if arm == "verified"
                    else [
                        partition(x, full)[0]
                        for x in nets[s, arm](torch.from_numpy(ims)).numpy()
                    ]
                )
                v = np.stack(
                    [
                        (h.object_net(x) - h.origin).double().numpy().sum(0)
                        for x in region_features(grid, ms)
                    ]
                )
                scalar = v @ weights[f"resize{s}"]
                prior = v @ weights[f"prior{s}"]
                metrics = []
                for j, (m, t) in enumerate(zip(ms[:4], z["truth"], strict=True)):
                    hit = int(matched(m, t).sum()) if len(m) else 0
                    metrics.append(
                        [
                            len(m) == hit == 4,
                            4 - hit,
                            len(m) - hit,
                            len(ms[4 + j]) == 0,
                            abs(scalar[j] - 4) < 0.5,
                            abs(prior[j] - 4) < 0.5,
                            scalar[j],
                            len(ms[4 + j]),
                        ]
                    )
                data.setdefault(f"{s}_{arm}", []).append(metrics)
    np.savez_compressed(root / f"{prefix}-{c}.npz", **data)


def cache(root, c):
    render(root, c)
    score(root, c, root, {a: root.parent / study for a, study in ARMS.items()})


def run(root):
    rd = draws(4, 16, 379119)
    result = {}
    gates = {}
    for s in (0, 1):
        for arm in (*ARMS, "verified"):
            key = f"{s}_{arm}"
            v = np.concatenate([np.load(root / f"out-{c}.npz")[key] for c in range(4)])
            d = result[key] = {}
            for j, p in enumerate(PALETTES):
                d[p] = {
                    k: describe(v[:, j, i], rd)
                    for i, k in enumerate(
                        (
                            "complete",
                            "missed",
                            "extra",
                            "blank",
                            "quantity",
                            "prior_quantity",
                            "scalar",
                            "blank_count",
                        )
                    )
                }
            rows = v[:, :, 0]
            for k, q in (
                ("object_change", rows[:, 1] - rows[:, 0]),
                ("tray_change", rows[:, 2] - rows[:, 0]),
                ("interaction", rows[:, 3] - rows[:, 1] - rows[:, 2] + rows[:, 0]),
            ):
                d[k] = describe(q, rd)
    for k in ("object_change", "tray_change", "interaction"):
        a, b = [result[f"{s}_full_close"][k] for s in (0, 1)]
        gates[k] = all(q[0] <= -0.10 and q[2] < 0 for q in (a, b)) or any(
            x[0] <= -0.20 and x[2] < 0 and y[0] <= 0.05 for x, y in ((a, b), (b, a))
        )
    (root / "summary.json").write_text(
        json.dumps(dict(systems=result, qualifying_factors=gates), indent=2) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--cell", type=int)
    a = p.parse_args()
    if a.cell is None:
        run(a.root)
    else:
        cache(a.root, a.cell)
