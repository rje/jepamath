"""Match scalar image motion while preserving a shared endpoint and physical displacement."""

import argparse, json
from pathlib import Path
import numpy as np
from scipy.ndimage import label
from inventory_material.exact import render_stocks, scene
from inventory_static.render import Reject
from motion_identity.render import layout


def cues(frames):
    d = np.abs(np.diff(frames.astype(np.int16), axis=0))
    return np.array([d.sum(), (d.max(-1) > 10).sum()], dtype=float)


def matched(seed, cell, sign):
    data, rec = layout(seed, cell)
    frames = data["frames"]
    goal = cues(frames[1])
    center = np.asarray(rec["center_xy"])
    dims = np.asarray(rec["full_half_extents"])
    base = scene(seed, cell)
    inner = np.array(base.scene.box.inner_size) / 2
    keep = data["box"].repeat(8, 0).repeat(8, 1) & ~data["hopper"]
    gen = np.random.default_rng(seed + 550095)
    angles = gen.uniform(0, 2 * np.pi, 64)
    options = []
    for start in range(0, len(angles), 8):
        travel = rec["physical_rms_motion"] * np.stack(
            [np.cos(angles[start : start + 8]), np.sin(angles[start : start + 8])],
            axis=-1,
        )
        valid = (abs(center + travel) + dims + 0.005 < inner).all(1)
        travel = travel[valid]
        if not len(travel):
            continue
        sets = [
            [(center + t * vec, dims)] for vec in travel for t in (0.25, 0.5, 0.75, 1.0)
        ]
        ims, _ = render_stocks(base, 0.018, sets, posed=True)
        for v in ims.reshape(len(travel), 4, 128, 128, 3):
            forward = np.concatenate([frames[0, :1], v])
            clip = np.concatenate([forward, forward[-2::-1]], axis=0)
            m = abs(forward.astype(np.int16) - data["empty"]).max(-1) > 10
            if (m & ~keep).any() or any(label(mm, np.ones((3, 3)))[1] != 1 for mm in m):
                continue
            rel = (cues(clip) - goal) / goal
            if rel[0] * sign >= 0 and abs(rel[0]) <= 0.02 and abs(rel[1]) <= 0.05:
                options.append((float(abs(rel[0]) + abs(rel[1])), clip, rel))
        if options:
            break
    if not options:
        raise Reject("no compatible motion magnitudes")
    _, clip, rel = min(options, key=lambda v: v[0])
    frames[0] = clip
    rec["matching_difference"] = rel.tolist()
    return data, rec


def run(dest, base, cell, count):
    from collections import Counter

    folder = dest / f"cell-{cell}"
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    bad = Counter()
    for i in range(count * 100):
        try:
            data, rec = matched(base + cell * 10000 + i, cell, (-1, 1)[len(rows) % 2])
        except Reject as e:
            bad[str(e)] += 1
            continue
        np.savez_compressed(folder / f"{rec['seed']}.npz", **data)
        rows.append(rec)
        if len(rows) == count:
            break
    (folder / "manifest.json").write_text(json.dumps(dict(rows=rows, rejected=bad)))
    assert len(rows) == count
    print(cell, len(rows), dict(bad), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    for k in ("base", "cell", "count"):
        p.add_argument(k, type=int)
    run(**vars(p.parse_args()))
