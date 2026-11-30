"""Render matched object and tray material substitutions with independent geometry checks."""

import argparse, json
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.ndimage import label
from inventory_static.render import Reject, positions, box_tokens, hopper_px
from inventory_material.exact import render_stocks, scene
from appearance.frames import luma

NAMES = ("original", "objects", "tray", "both")
OBJECTS = ((0.70, 0.65, 0.98, 1.0), (0.98, 0.62, 0.75, 1.0))
TRAYS = ((0.52, 0.17, 0.12, 1.0), (0.10, 0.39, 0.42, 1.0))


def settings(base, seed, object_palette=OBJECTS, tray_palette=TRAYS):
    obj = object_palette[seed % 2]
    tray = tray_palette[(seed // 2) % 2]
    new_scene = base.scene.model_copy(
        update=dict(box=base.scene.box.model_copy(update=dict(color=tray)))
    )
    objects = [o.model_copy(update=dict(color=obj)) for o in base.objects]
    return [
        base,
        base.model_copy(update=dict(objects=objects)),
        base.model_copy(update=dict(scene=new_scene)),
        base.model_copy(update=dict(objects=objects, scene=new_scene)),
    ]


def capture(bases, shape, parts, empties, keep):
    sets = [parts, *[parts[:j] + parts[j + 1 :] for j in range(len(parts))]]
    images = []
    truth = []
    anchor = None
    cores = []
    gray = []
    for base, empty in zip(bases, empties, strict=True):
        ims, seg = render_stocks(base, 0.018, sets, shape)
        if anchor is None:
            anchor = seg[0]
        else:
            assert np.array_equal(anchor, seg[0])
        im = ims[0]
        m = abs(im.astype(np.int16) - ims[1:]).max(-1) > 10
        fg = abs(im.astype(np.int16) - empty).max(-1) > 10
        if (
            not np.array_equal(fg, m.any(0))
            or (m & ~keep).any()
            or (m.sum(0) > 1).any()
            or label(fg, np.ones((3, 3)))[1] != len(parts)
        ):
            raise Reject("unresolved RGB foreground")
        if any(label(mask, np.ones((3, 3)))[1] != 1 for mask in m):
            raise Reject("fragmented removal mask")
        s = anchor[:: anchor.shape[0] // 128, :: anchor.shape[1] // 128]
        core = min(int(((s == j + 1) & keep).sum()) for j in range(len(parts)))
        if core < 8:
            raise Reject("small core")
        diff = abs(luma(im).astype(np.int16) - luma(empty))
        gray.extend([int((mask & (diff > 10)).sum()) for mask in m])
        cores.append(core)
        images.append(im)
        truth.append(m)
    if np.array_equal(images[0], images[1]) or np.array_equal(images[2], images[3]):
        raise Reject("object color unchanged")
    return np.stack(images), np.stack(truth), min(cores), min(gray)


def layout(seed, cell, shape, object_palette=OBJECTS, tray_palette=TRAYS):
    base = scene(seed, cell)
    bases = settings(base, seed, object_palette, tray_palette)
    inner = np.asarray(base.scene.box.inner_size) / 2
    box = box_tokens(base)
    hopper, ring = hopper_px(base, 128, 8)
    keep = box.repeat(8, 0).repeat(8, 1) & ~hopper
    empties = np.stack([render_stocks(b, 0.018, [[]], shape)[0][0] for b in bases])
    assert np.array_equal(empties[0], empties[1]) and np.array_equal(
        empties[2], empties[3]
    )
    tray_delta = abs(empties[0].astype(np.int16) - empties[2]).max(-1) > 10
    assert tray_delta[keep].mean() > 0.2
    rng = np.random.default_rng(seed)
    frames = [empties]
    refs = []
    attempts = Counter()
    cores = []
    gray = []
    for n in range(1, 7):
        for trial in range(100):
            radii = rng.uniform(0.012, 0.026, n)
            if shape == "box":
                asp = np.exp(rng.uniform(-1.45, 1.45, n))
                dims = np.c_[radii * np.sqrt(asp), radii / np.sqrt(asp)]
                bound = np.linalg.norm(dims, axis=1)
            else:
                bound = 2 * radii / np.sqrt(np.pi)
                dims = np.stack([bound, bound], axis=1)
            try:
                xy = positions(rng, bound, 0.105, inner)
                imgs, m, c, g = capture(
                    bases, shape, list(zip(xy, dims, strict=True)), empties, keep
                )
            except Reject as e:
                attempts[str(e)] += 1
                continue
            frames.append(imgs)
            refs.append(m)
            cores.append(c)
            gray.append(g)
            break
        else:
            raise Reject(f"unfilled count {n}")
    return dict(
        frames=np.stack(frames, axis=1),
        reference=np.concatenate(refs, axis=1),
        box=box,
        hopper=hopper,
        ring=ring,
    ), dict(
        seed=seed,
        min_core=min(cores),
        min_gray_core=min(gray),
        rejected_candidates=dict(attempts),
        changed_blank_fraction=float(tray_delta[keep].mean()),
    )


def run(root, base, cell, total, shape, object_palette=OBJECTS, tray_palette=TRAYS):
    folder = root / shape / f"cell-{cell}"
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    rejects = Counter()
    for j in range(total * 6):
        try:
            d, r = layout(
                base + cell * 10000 + j, cell, shape, object_palette, tray_palette
            )
        except Reject as e:
            rejects[str(e)] += 1
            continue
        np.savez_compressed(folder / f"{r['seed']}.npz", **d)
        rows.append(r)
        if len(rows) == total:
            break
    assert len(rows) == total
    (folder / "manifest.json").write_text(
        json.dumps(dict(rows=rows, rejections=rejects))
    )
    print(shape, cell, total, rejects, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    for a in ("base", "cell", "total"):
        p.add_argument(a, type=int)
    p.add_argument("shape", choices=("box", "cylinder"))
    run(**vars(p.parse_args()))
