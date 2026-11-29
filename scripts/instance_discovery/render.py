"""Independent still scenes for unprompted discovery, including unseen set sizes."""

import argparse, json
from pathlib import Path
import numpy as np
from scipy.ndimage import label
from inventory_static.render import Reject, positions, box_tokens, hopper_px
from inventory_material.exact import render_stocks, scene


def layout(seed, cell, shape):
    rng = np.random.default_rng(seed)
    base = scene(seed, cell)
    inner = np.asarray(base.scene.box.inner_size) / 2
    box = box_tokens(base)
    hopper, ring = hopper_px(base, 128, 8)
    keep = box.repeat(8, 0).repeat(8, 1) & ~hopper
    empty = render_stocks(base, 0.018, [[]], shape)[0][0]
    frames = [empty]
    targets = []
    mincore = 100000
    retries = 0
    for n in range(1, 7):
        for attempt in range(90):
            radii = rng.uniform(0.012, 0.026, n)
            if shape == "box":
                asp = np.exp(rng.uniform(-1.45, 1.45, n))
                dims = np.c_[radii * np.sqrt(asp), radii / np.sqrt(asp)]
                bound = np.linalg.norm(dims, axis=1)
            else:
                rr = 2 * radii / np.sqrt(np.pi)
                dims = np.c_[rr, rr]
                bound = rr
            try:
                xy = positions(rng, bound, 0.105, inner)
            except Reject:
                continue
            pieces = list(zip(xy, dims))
            imgs, segs = render_stocks(
                base,
                0.018,
                [pieces] + [pieces[:j] + pieces[j + 1 :] for j in range(n)],
                shape,
            )
            masks = np.abs(imgs[0].astype(np.int16) - imgs[1:]).max(-1) > 10
            fg = np.abs(imgs[0].astype(np.int16) - empty).max(-1) > 10
            if masks.any(0).sum() != fg.sum() or not np.array_equal(masks.any(0), fg):
                continue
            if (
                np.any(masks.sum(0) > 1)
                or np.any(fg & ~keep)
                or label(fg, np.ones((3, 3)))[1] != n
            ):
                continue
            seg = segs[0, :: segs.shape[1] // 128, :: segs.shape[2] // 128]
            core = min(int(((seg == i) & keep).sum()) for i in range(1, n + 1))
            if core < 8 or any(label(m, np.ones((3, 3)))[1] != 1 for m in masks):
                continue
            mincore = min(mincore, core)
            retries += attempt
            frames.append(imgs[0])
            targets.extend(masks)
            break
        else:
            raise Reject("unfilled quantity")
    return dict(
        frames=np.stack(frames),
        reference=np.stack(targets),
        box=box,
        hopper=hopper,
        ring=ring,
        empty=empty,
    ), dict(seed=seed, min_core=mincore, retries=retries)


def run(dest, base, cell, count, shape):
    folder = dest / f"cell-{cell}"
    folder.mkdir(exist_ok=True, parents=True)
    rows = []
    failed = []
    for j in range(count * 3):
        sid = base + cell * 10000 + j
        try:
            a, r = layout(sid, cell, shape)
        except Reject as e:
            failed.append([sid, str(e)])
            continue
        np.savez_compressed(folder / f"{sid}.npz", **a)
        rows.append(r)
        if len(rows) == count:
            break
    assert len(rows) == count
    (folder / "manifest.json").write_text(json.dumps(dict(rows=rows, rejected=failed)))
    print(cell, len(rows), min(r["min_core"] for r in rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    for k in ("base", "cell", "count"):
        p.add_argument(k, type=int)
    p.add_argument("shape", choices=["box", "cylinder"])
    run(**vars(p.parse_args()))
