"""Cross the area and elongation of one focal object while holding its center fixed."""

import argparse, json
from pathlib import Path
import numpy as np
from scipy.ndimage import label
from inventory_material.exact import render_stocks, scene
from inventory_static.render import hopper_px, box_tokens, Reject


def layout(seed, cell):
    rng = np.random.default_rng(seed)
    base = scene(seed, cell)
    inner = np.asarray(base.scene.box.inner_size) / 2
    box = box_tokens(base)
    hopper, ring = hopper_px(base, 128, 8)
    keep = box.repeat(8, 0).repeat(8, 1) & ~hopper
    size = [rng.uniform(0.014, 0.019), rng.uniform(0.031, 0.036)]
    ratio = np.array([rng.uniform(1.05, 1.65), rng.uniform(8.0, 11.0)])
    if rng.random() < 0.5:
        ratio = 1 / ratio
    dims = np.array([[[s * np.sqrt(a), s / np.sqrt(a)] for a in ratio] for s in size])
    cover = dims.max((0, 1))
    avail = inner - 0.007 - cover
    if (avail <= 0).any():
        raise Reject("room")
    center = rng.uniform(-avail, avail)
    fixed = rng.uniform(0.013, 0.021, 2)
    for _ in range(128):
        pos = rng.uniform(-inner + 0.009 + fixed, inner - 0.009 - fixed)
        if np.any(abs(pos - center) > fixed + cover + 0.014):
            break
    else:
        raise Reject("partner")
    sets = (
        [[], [(pos, fixed)]]
        + [[(center, dims[i, j])] for i, j in np.ndindex(2, 2)]
        + [[(center, dims[i, j]), (pos, fixed)] for i, j in np.ndindex(2, 2)]
    )
    ims, seg = render_stocks(base, 0.018, sets)
    e = ims[0]
    partner = np.abs(ims[1].astype(np.int16) - e).max(-1) > 10
    frames = ims[2:].reshape(2, 2, 2, 128, 128, 3)
    ref = []
    stats = []
    for i, j in np.ndindex(2, 2):
        focal = np.abs(frames[0, i, j].astype(np.int16) - e).max(-1) > 10
        joint = np.abs(frames[1, i, j].astype(np.int16) - e).max(-1) > 10
        if not np.array_equal(joint, focal | partner) or not np.array_equal(
            focal, np.abs(frames[1, i, j].astype(np.int16) - ims[1]).max(-1) > 10
        ):
            raise Reject("mask mismatch")
        if (
            (joint & ~keep).any()
            or label(joint, np.ones((3, 3)))[1] != 2
            or label(focal, np.ones((3, 3)))[1] != 1
        ):
            raise Reject("unresolved")
        sg = seg[6 + i * 2 + j, :: seg.shape[1] // 128, :: seg.shape[2] // 128]
        if min(int(((sg == t) & keep).sum()) for t in (1, 2)) < 8:
            raise Reject("core")
        wh = np.ptp(np.argwhere(focal), axis=0) + 1
        stats.append(
            [
                int(focal.sum()),
                float(wh.max() / wh.min()),
                float(4 * np.prod(dims[i, j]) * 0.018),
            ]
        )
        ref.append(focal)
    return dict(
        frames=frames,
        focal=np.stack(ref).reshape(2, 2, 128, 128),
        partner=partner,
        empty=e,
        box=box,
        ring=ring,
        hopper=hopper,
    ), dict(seed=seed, metrics=stats)


def run(dest, base, cell, n):
    folder = dest / f"cell-{cell}"
    folder.mkdir(exist_ok=True, parents=True)
    rows = []
    rejected = []
    for idx in range(n * 8):
        seed = base + idx + cell * 10000
        try:
            data, rec = layout(seed, cell)
        except Reject as e:
            rejected.append([seed, str(e)])
            continue
        np.savez_compressed(folder / f"{seed}.npz", **data)
        rows.append(rec)
        if len(rows) == n:
            break
    (folder / "manifest.json").write_text(
        json.dumps(dict(rows=rows, rejected=rejected))
    )
    assert len(rows) == n
    print(cell, len(rows), len(rejected), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    for k in ("base", "cell", "n"):
        p.add_argument(k, type=int)
    run(**vars(p.parse_args()))
