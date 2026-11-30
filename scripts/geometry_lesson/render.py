"""Film a normal and a changed piece following identical paths in each paired layout."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from inventory_static.render import Reject, scene
from motion_grouping.render import path, render_paths


def place(rng, dims, inner):
    centers = np.empty_like(dims)
    order = np.argsort(-dims.max(1))
    for k, j in enumerate(order):
        previous = order[:k]
        rim = np.minimum(0.105, inner - dims[j] - 0.012)
        if (rim <= 0).any():
            raise Reject("piece too long")
        candidates = rng.uniform(-rim, rim, size=(200, 2))
        delta = abs(candidates[:, None] - centers[previous])
        valid = (delta > dims[j] + dims[previous] + 0.013).any(-1).all(-1)
        if not valid.any():
            raise Reject("pair packing")
        centers[j] = candidates[np.flatnonzero(valid)[0]]
    return centers


def shoot(seed, cell, n, large, long, *, shrink=False, shrink_range=(0.008, 0.012)):
    rng = np.random.default_rng(seed)
    base = scene(seed, cell)
    inner = np.asarray(base.scene.box.inner_size) / 2
    scale = rng.uniform(0.012, 0.026, n)
    shape = np.exp(rng.uniform(-1.45, 1.45, n))
    focal = rng.integers(n)
    scale[focal] = rng.uniform(0.014, 0.019)
    sign = rng.choice([-1, 1])
    shape[focal] = rng.uniform(1.05, 1.65) ** sign
    normal = np.c_[scale * np.sqrt(shape), scale / np.sqrt(shape)]
    if shrink:
        scale[focal] = rng.uniform(*shrink_range)
    if large:
        scale[focal] = rng.uniform(0.030, 0.037)
    if long:
        shape[focal] = rng.uniform(8, 13) ** sign
    changed = np.c_[scale * np.sqrt(shape), scale / np.sqrt(shape)]
    bounds = np.maximum(normal, changed)
    if (inner - bounds - 0.012 <= 0).any():
        raise Reject("piece too long")
    for _ in range(10):
        try:
            centers = place(rng, bounds, inner)
            routes = [path(rng, centers, bounds, j, inner) for j in range(n)]
            break
        except Reject:
            continue
    else:
        raise Reject("paired paths")
    control = render_paths(base, seed, centers, normal, routes)
    treatment = render_paths(base, seed, centers, changed, routes)
    c, t = control[0], treatment[0]
    others = np.arange(n) != focal
    allowed = c["reference"][focal] | t["reference"][focal]
    delta = abs(c["clips"][others].astype(np.int16) - t["clips"][others]).max(-1)
    if (
        not np.array_equal(c["reference"][others], t["reference"][others])
        or (delta[..., ~allowed] > 10).any()
    ):
        raise Reject("paired retinal change outside focal piece")
    return (
        control,
        treatment,
        dict(focal=int(focal), large=bool(large), elongated=bool(long)),
    )


def run(dest, base, cell, per_cell, intervention):
    arms = ["ordinary", "broader"]
    folders = [dest / arm / f"cell-{cell}" for arm in arms]
    for folder in folders:
        folder.mkdir(parents=True, exist_ok=True)
    if intervention == "both":
        conditions = [(1, 0), (0, 1), (1, 1), (1, 1)]
    else:
        conditions = [(int(intervention == "size"), int(intervention == "elongation"))]
    if per_cell % (len(conditions) * 4):
        raise ValueError("Need balanced quantities and changed geometry per cell")
    settings = [(n, *effects) for n in range(2, 6) for effects in conditions]
    settings *= per_cell // len(settings)
    np.random.default_rng(base + cell).shuffle(settings)
    manifests = [[], []]
    rejected = Counter()
    for j in range(per_cell * 200):
        seed = base + cell * 10000 + j
        try:
            ordinary, broader, assignment = shoot(
                seed, cell, *settings[len(manifests[0])]
            )
        except Reject as e:
            rejected[str(e)] += 1
            continue
        for folder, (arrays, row), log in zip(
            folders, (ordinary, broader), manifests, strict=True
        ):
            np.savez_compressed(folder / f"{seed}.npz", **arrays)
            log.append(dict(**row, **assignment))
        if len(manifests[0]) == per_cell:
            break
    for folder, rows in zip(folders, manifests, strict=True):
        (folder / "manifest.json").write_text(
            json.dumps(dict(rows=rows, rejected=rejected))
        )
    print(cell, len(manifests[0]), dict(rejected), flush=True)
    assert len(manifests[0]) == per_cell


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    for arg in ("base", "cell", "per_cell"):
        p.add_argument(arg, type=int)
    p.add_argument("intervention", choices=["both", "size", "elongation"])
    run(**vars(p.parse_args()))
