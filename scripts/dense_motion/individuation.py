"""Same terminal RGB with one rigid piece or two pieces that separated and rejoined."""

import argparse
from collections import Counter
from pathlib import Path
import json
import numpy as np
import torch
from scipy.ndimage import label
from dense_motion.data import window
from dense_motion.evaluate import load, partition
from dense_motion.invariance_pack import hidden
from dense_motion.profile_transfer import matched
from inventory_material.exact import render_stocks
from inventory_static.render import Reject, box_tokens, hopper_px, scene
from inventory_static.model import read, sha
from learned_contributions.evaluate import draws
from motion_grouping.analyze import describe
from motion_affinity.terminal_confirm import FrozenModels


def make(sid, c, residents):
    rng = np.random.default_rng(sid)
    base = scene(sid, c)
    box = box_tokens(base)
    hopper, ring = hopper_px(base, 128, 8)
    info = dict(box=box, hopper=hopper, ring=ring)
    keep = window(info)
    axis = rng.integers(2)
    along = np.eye(2)[axis]
    across = along[::-1]
    a = rng.uniform(0.011, 0.017)
    b = rng.uniform(0.012, 0.019)
    dims = a * along + b * across
    whole = 2 * a * along + b * across
    gap = rng.uniform(0.012, 0.024)
    drift = rng.choice([-1, 1]) * rng.uniform(0.012, 0.027) * across
    origin = rng.uniform(-0.04, 0.04, 2)
    inner = np.array(base.scene.box.inner_size) / 2
    extent = whole + gap * along + abs(drift)
    if (abs(origin) + extent + 0.005 >= inner).any():
        raise Reject("focal wall")
    fixed = []
    for j in range(residents):
        side = rng.uniform(0.012, 0.019, 2)
        for attempt in range(200):
            xy = rng.uniform(-0.105, 0.105, 2)
            if (abs(xy) + side + 0.006 >= inner).any() or np.all(
                abs(xy - origin) < side + extent + 0.010
            ):
                continue
            if any(np.all(abs(xy - v) < side + dim + 0.009) for v, dim in fixed):
                continue
            fixed.append((xy, side))
            break
        else:
            raise Reject("resident packing")

    def placed(t, split):
        center = origin + t * drift
        return fixed + (
            [(center + (a + t * gap) * sg * along, dims) for sg in (-1, 1)]
            if split
            else [(center, whole)]
        )

    rest = render_stocks(
        base, 0.018, [placed(0, False), placed(0, True), []], "box", posed=True
    )[0]
    if not np.array_equal(rest[0], rest[1]):
        raise Reject("resting RGB differs")
    sequence = []
    peak_masks = []
    for split in (False, True):
        top = placed(1, split)
        stages = [placed(t, split) for t in (0.25, 0.5, 0.75, 1.0)]
        drops = [top[:j] + top[j + 1 :] for j in range(len(top))]
        rendered = render_stocks(base, 0.018, stages + drops, "box", posed=True)[0]
        m = abs(rendered[3].astype(np.int16) - rendered[4:]).max(-1) > 10
        fg = abs(rendered[3].astype(np.int16) - rest[2]).max(-1) > 10
        if (
            (m.sum((1, 2)) < 12).any()
            or (m & ~keep).any()
            or (m.sum(0) > 1).any()
            or not np.array_equal(fg, m.any(0))
            or label(fg, np.ones((3, 3)))[1] != len(top)
        ):
            raise Reject("unresolved peak")
        sequence.append(np.concatenate([rest[:1], rendered[:4]]))
        peak_masks.append(m)
    # The physically prescribed return follows exactly the outward path in reverse.
    pre = int(rng.integers(2, 6))
    pause = int(rng.integers(1, 4))
    order = [0] * pre + [1, 2, 3] + [4] * pause + [3, 2, 1] + [0] * 8
    return dict(
        unique=np.stack(sequence),
        order=order,
        one=peak_masks[0],
        two=peak_masks[1],
        **info,
    )


@torch.inference_mode()
def cache(root, c):
    home = root.parent
    dest = root / f"cell-{c}"
    dest.mkdir(parents=True, exist_ok=True)
    assert all(
        sha(Path(f)) == v
        for f, v in read(home / "stock-invariance/held-lock.json").items()
    )
    model = FrozenModels(home)
    nets = [load(home / "thin-motion", s, "thin") for s in (0, 1)]
    with np.load(home / "stock-invariance/results/directions.npz") as z:
        w = [z[f"resize{s}"] for s in (0, 1)]
    rows = []
    reject = Counter()
    data = {}
    for rank in range(16):
        n = 1 + rank % 4
        for attempt in range(500):
            sid = 384_100_000 + c * 200_000 + rank * 1000 + attempt
            try:
                z = make(sid, c, n)
            except Reject as e:
                reject[str(e)] += 1
                continue
            break
        else:
            raise RuntimeError((rank, reject))
        rows.append(dict(seed=sid, residents=n))
        np.savez_compressed(dest / f"{sid}.npz", **z)
        ims = z["unique"].reshape(10, 128, 128, 3)
        for s, h in enumerate(nets):
            pred = [
                partition(v, window(z))[0] for v in h(torch.from_numpy(ims)).numpy()
            ]
            v = (
                np.stack([x.sum(0) for x in hidden(ims, z, s, model, regions=pred)])
                @ w[s]
            )
            tally = np.array([len(a) for a in pred]).reshape(2, 5)
            val = v.reshape(2, 5)
            assert val[0, 0] == val[1, 0] and tally[0, 0] == tally[1, 0]
            peak = []
            for m, t in zip((pred[4], pred[9]), (z["one"], z["two"]), strict=True):
                peak.append(len(m) == len(t) and matched(m, t).all())
            data.setdefault(f"{s}_peak", []).append(peak)
            data.setdefault(f"{s}_values", []).append(val)
            data.setdefault(f"{s}_tally", []).append(tally)
    (dest / "manifest.json").write_text(
        json.dumps(dict(rows=rows, rejected=dict(reject))) + "\n"
    )
    np.savez_compressed(root / f"out-{c}.npz", **data)


def summary(root):
    rd = draws(4, 16, 384119)
    out = {}
    gates = {}
    targets = np.tile(np.arange(1, 5), 16)[:, None] + [1, 2]
    for s in (0, 1):
        d = out[s] = {}

        def loadkey(k):
            return np.concatenate(
                [np.load(root / f"out-{c}.npz")[f"{s}_{k}"] for c in range(4)]
            )

        d["peak_detect"] = describe(loadkey("peak").all(1), rd)
        for k in ("values", "tally"):
            x = loadkey(k)
            m = d[k] = {}
            raw = {}
            for j, v in (
                ("rest", x[:, :, 0]),
                ("peak", x[:, :, -1]),
                ("memory", x.max(2)),
                ("collapsed_memory", x[:, :, 0]),
            ):
                hit = abs(v - targets) < 0.5
                both = raw[j] = hit.all(1)
                m[j] = dict(
                    joint=describe(both, rd),
                    one=describe(hit[:, 0], rd),
                    two=describe(hit[:, 1], rd),
                    by_resident=[float(both[i::4].mean()) for i in range(4)],
                )
            dif = raw["memory"].astype(float) - raw["collapsed_memory"]
            m["memory_gain"] = describe(dif, rd)
        g = d["values"]["memory_gain"]
        gates[s] = d["values"]["peak"]["joint"][0] >= 0.90 and g[0] >= 0.20 and g[1] > 0
    (root / "summary.json").write_text(
        json.dumps(
            dict(systems=out, qualify=all(gates.values()), gates=gates), indent=2
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--cell", type=int)
    a = p.parse_args()
    if a.cell is None:
        summary(a.root)
    else:
        cache(a.root, a.cell)
