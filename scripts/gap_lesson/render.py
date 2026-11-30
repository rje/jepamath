"""Paired near/far cylinder motion, sharing each moving piece's displacement at every frame."""

import argparse, json
from pathlib import Path
import numpy as np
from cylinder_spacing.render import geometry, render
from motion_grouping.render import render_paths
from inventory_static.render import Reject, box_tokens, hopper_px


def trajectory(rng, starts, radius, j, inner):
    # Each leg must fit both trays and clear all stationary cylinders along the continuous segment.
    others = np.arange(len(radius)) != j
    previous = [np.zeros(2)]
    for leg in range(2):
        start = previous[-1]
        end = rng.uniform(-0.17, 0.17, (1200, 2))
        delta = end - start
        accept = np.ones(len(end), bool)
        for old in previous:
            accept &= np.linalg.norm(end - old, axis=1) > 2 * radius[j] + 0.014
        for xy in starts:
            accept &= (abs(xy[j] + end) + radius[j] + 0.007 < inner).all(1)
            accept &= (abs(xy[j] + end) < 0.105).all(1)
            offsets = xy[others] - (xy[j] + start)
            t = np.clip(
                (offsets @ delta.T) / np.maximum((delta * delta).sum(1), 1e-12), 0, 1
            )
            distance = np.linalg.norm(
                offsets[:, None, :] - t[:, :, None] * delta[None], axis=2
            )
            initial = np.linalg.norm(offsets, axis=1)
            clearance = np.minimum(initial - 1e-8, radius[others] + radius[j] + 0.022)
            accept &= (distance >= clearance[:, None]).all(0)
            accept &= (
                np.linalg.norm(xy[others, None, :] - (xy[j] + end), axis=2)
                >= (radius[others] + radius[j] + 0.022)[:, None]
            ).all(0)
        valid = np.flatnonzero(accept)
        if not len(valid):
            raise Reject("no common movement")
        previous.append(end[rng.choice(valid)])
    return np.concatenate(
        [
            np.linspace(previous[0], previous[1], 5),
            np.linspace(previous[1], previous[2], 5)[1:],
        ]
    )


def shoot(seed, cell, n):
    rng = np.random.default_rng(seed + 191451)
    base, far, near, radius, j = geometry(seed, cell, n)
    starts = [far, near]
    box = box_tokens(base)
    hopper, _ = hopper_px(base, 128, 8)
    keep = box.repeat(8, 0).repeat(8, 1) & ~hopper
    f, c = [render(base, xy, radius, n, keep) for xy in starts]
    if f[2][0] < 5 or c[2][0] > 3 or c[2][1:] != (0, j):
        raise Reject("gap contrast")
    if not np.array_equal(f[1][1:], c[1][1:]):
        raise Reject("stationary reference")
    inner = np.asarray(base.scene.box.inner_size) / 2
    routes = [trajectory(rng, starts, radius, k, inner) for k in range(n)]
    dims = np.repeat(radius[:, None], 2, axis=1)
    outputs = []
    for xy, static in zip(starts, (f, c), strict=True):
        paths = [p + xy[k] for k, p in enumerate(routes)]
        data, row = render_paths(base, seed, xy, dims, paths, "cylinder")
        if not np.array_equal(data["reference"], static[1]) or not np.array_equal(
            data["clips"][0, 0], static[0]
        ):
            raise Reject("motion and static render differ")
        if not np.array_equal(
            abs(static[0].astype(np.int16) - data["empty"]).max(-1) > 10,
            static[1].any(0),
        ):
            raise Reject("ambiguous initial foreground")
        outputs.append((data, row))
    return outputs, dict(
        seed=seed,
        objects=n,
        neighbor=j,
        gaps=[f[2][0], c[2][0]],
        paths=[p.tolist() for p in routes],
    )


def run(root, base, cell, total):
    folders = [root / arm / f"cell-{cell}" for arm in ("wide", "narrow")]
    for f in folders:
        f.mkdir(parents=True, exist_ok=True)
    rows = []
    rejects = {}
    for offset in range(9000):
        seed = base + cell * 10000 + offset
        n = 2 + len(rows) % 4
        try:
            items, row = shoot(seed, cell, n)
        except Reject as e:
            name = str(e)
            rejects[name] = rejects.get(name, 0) + 1
            continue
        row["checks"] = []
        for folder, (d, stats) in zip(folders, items, strict=True):
            np.savez_compressed(folder / f"{seed}.npz", **d)
            row["checks"].append(stats)
        rows.append(row)
        if len(rows) == total:
            break
    assert total % 4 == 0 and len(rows) == total
    for folder in folders:
        (folder / "manifest.json").write_text(
            json.dumps(dict(rows=rows, rejected=rejects))
        )
    print(cell, len(rows), rejects, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    for k in ("base", "cell", "total"):
        p.add_argument(k, type=int)
    run(**vars(p.parse_args()))
