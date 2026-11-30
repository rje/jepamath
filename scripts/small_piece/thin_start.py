"""Select a three-pixel-wide starting piece before testing its motion paths."""

import argparse, json
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.ndimage import label, distance_transform_edt
from inventory_material.exact import render_stocks, scene
from inventory_static.render import Reject
from geometry_lesson.render import place
from motion_grouping.render import path, render_paths, box_tokens, hopper_px
from motion_grouping.footprints import difference


def start(seed, cell, count, near):
    rng = np.random.default_rng(seed)
    base = scene(seed, cell)
    inner = np.asarray(base.scene.box.inner_size) / 2
    j = count - 1
    scale = rng.uniform(0.013, 0.026, count)
    aspect = np.exp(rng.uniform(-1.4, 1.4, count))
    ordinary = np.c_[scale * np.sqrt(aspect), scale / np.sqrt(aspect)]
    small = ordinary.copy()
    shape = rng.uniform(0.0027, 0.0054), rng.uniform(0.0055, 0.0105)
    small[j] = shape if rng.integers(2) else shape[::-1]
    ordinary[j] = small[j] * rng.uniform(2.4, 3.2)
    centers = place(rng, ordinary, inner)
    # Anchor the focal piece over the full tray and put one neighbor at a controlled distance.
    centers[j] = rng.uniform(-inner + ordinary[j] + 0.008, inner - ordinary[j] - 0.008)
    axis = int(rng.integers(2))
    delta = rng.uniform(0.003, 0.023) if near else rng.uniform(0.040, 0.078)
    sign = 1 if rng.integers(2) else -1
    centers[0] = centers[j]
    centers[0, axis] += sign * (ordinary[0, axis] + ordinary[j, axis] + delta)
    centers[0, 1 - axis] += rng.uniform(-1, 1) * ordinary[0, 1 - axis]
    if np.any(abs(centers) + ordinary + 0.003 >= inner):
        raise Reject("rim")
    for k in range(1, count):
        if (
            (abs(centers[:k] - centers[k]) < ordinary[:k] + ordinary[k] + 0.003).all(-1)
        ).any():
            raise Reject("overlap")
    stocks = list(zip(centers, small))
    imgs, seg = render_stocks(
        base, 0.018, [[], stocks, stocks[:-1], list(zip(centers, ordinary))]
    )
    empty, im, without, big = imgs
    box = box_tokens(base)
    hopper, ring = hopper_px(base, 128, 8)
    keep = box.repeat(8, 0).repeat(8, 1) & ~hopper
    mask = difference(im, without)
    area = int(mask.sum())
    if not 11 <= area <= 19:
        raise Reject("area")
    y, x = np.where(mask)
    if min(np.ptp(x), np.ptp(y)) != 2:
        raise Reject("width")
    for whole in (im, big):
        fg = difference(whole, empty)
        if (fg & ~keep).any() or label(fg, np.ones((3, 3)))[1] != count:
            raise Reject("visibility")
    stride = seg.shape[1] // 128
    core = min(
        int(((seg[t, ::stride, ::stride] == k) & keep).sum())
        for t in (1, 3)
        for k in range(1, count + 1)
    )
    if core < 8:
        raise Reject("initial core")
    others = difference(without, empty) & keep
    gap = float(distance_transform_edt(~others)[mask].min())
    if not ((2 <= gap <= 9) if near else (10 <= gap <= 20)):
        raise Reject("gap")
    bigmask = difference(big, without)
    if bigmask.sum() < 50 or (mask & ~keep).any():
        raise Reject("control visibility")
    return (
        (base, centers, ordinary, small),
        dict(
            images=np.stack((big, im)),
            ref=np.stack((bigmask, mask)),
            empty=empty,
            box=box,
            hopper=hopper,
            ring=ring,
        ),
        dict(seed=seed, count=count, near=near, area=area, gap=gap, core=core),
    )


def run(root, cell, confirm=False, fit=False):
    dest = root / f"cell-{cell}"
    dest.mkdir(exist_ok=True, parents=True)
    chosen = []
    rejected = Counter()
    settings = [(count, bool((cell + count) % 2)) for count in range(2, 6)]
    if confirm or fit:
        settings = [
            (count, near)
            for _ in range(8 if fit else 4)
            for count in range(2, 6)
            for near in (False, True)
        ]
    for index, (count, near) in enumerate(settings):
        for attempt in range(1200):
            seed = (
                (284000000 if fit else 283000000) + cell * 150000 + index * 1200
                if confirm or fit
                else 282000000 + cell * 10000 + index * 1800
            ) + attempt
            try:
                physical, data, row = start(seed, cell, count, near)
            except Reject as exc:
                rejected[str(exc)] += 1
                continue
            base, centers, ordinary, small = physical
            rng = np.random.default_rng([seed, 282026])
            paths_failed = Counter()
            for _ in range(8):
                try:
                    routes = [
                        path(
                            rng,
                            centers,
                            ordinary,
                            k,
                            np.asarray(base.scene.box.inner_size) / 2,
                        )
                        for k in range(count)
                    ]
                    pair = [
                        render_paths(base, seed, centers, dims, routes)
                        for dims in (ordinary, small)
                    ]
                    assert all(
                        np.array_equal(v[0]["clips"][0, 0], img)
                        for v, img in zip(pair, data["images"])
                    )
                    assert all(
                        np.array_equal(v[0]["reference"][-1], ref)
                        for v, ref in zip(pair, data["ref"])
                    )
                    if fit:
                        ctrl, tiny = (v[0] for v in pair)
                        if not np.array_equal(
                            ctrl["reference"][:-1], tiny["reference"][:-1]
                        ):
                            raise Reject("changed stationary reference")
                        allowed = ctrl["reference"][-1] | tiny["reference"][-1]
                        changed = (
                            abs(
                                ctrl["clips"][:-1].astype(np.int16) - tiny["clips"][:-1]
                            ).max(-1)
                            > 10
                        )
                        if changed[..., ~allowed].any():
                            raise Reject("paired change outside the focal piece")
                    row["motion"] = [x[1] for x in pair]
                    break
                except Reject as exc:
                    paths_failed[str(exc)] += 1
            row["rejected_paths"] = paths_failed
            if fit:
                if "motion" not in row:
                    rejected["no qualified matched paths"] += 1
                    continue
                for arm, (movie, _) in zip(("ordinary", "small"), pair, strict=True):
                    folder = root / arm / f"cell-{cell}"
                    folder.mkdir(exist_ok=True, parents=True)
                    np.savez_compressed(folder / f"{seed}.npz", **movie)
            else:
                np.savez_compressed(dest / f"{seed}.npz", **data)
            chosen.append(row)
            break
    (dest / "manifest.json").write_text(
        json.dumps(dict(rows=chosen, rejected=rejected))
    )
    if fit and len(chosen) != len(settings):
        raise RuntimeError("Unfilled fitting cell")
    print(
        cell,
        [(r["count"], r["area"], r["gap"], "motion" in r) for r in chosen],
        rejected,
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("cell", type=int)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--confirm", action="store_true")
    mode.add_argument("--fit", action="store_true")
    run(**vars(p.parse_args()))
