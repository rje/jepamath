"""Film equal-volume compact and very thin pieces on identical single-object motion paths."""

import argparse, json
from collections import Counter
from pathlib import Path
import numpy as np
from dense_motion.profile_transfer import elongation
from geometry_lesson.render import place
from inventory_static.render import Reject, scene
from motion_grouping.render import path, render_paths
from motion_grouping.footprints import motion_target


def film(seed, c, n, vertical):
    rng = np.random.default_rng(seed)
    base = scene(seed, c)
    inner = np.array(base.scene.box.inner_size) / 2
    focal = rng.integers(n)
    side = rng.uniform(0.012, 0.021, n)
    side[focal] = rng.uniform(0.008, 0.014)
    ratios = np.exp(rng.uniform(-0.65, 0.65, n))
    ratios[focal] = rng.uniform(0.8, 1.25)
    normal = np.stack((side * np.sqrt(ratios), side / np.sqrt(ratios)), 1)
    ratios[focal] = rng.uniform(12, 32) ** (-1 if vertical else 1)
    thin = np.stack((side * np.sqrt(ratios), side / np.sqrt(ratios)), 1)
    assert np.allclose(normal.prod(1), thin.prod(1))
    bounds = np.maximum(normal, thin)
    centers = place(rng, bounds, inner)
    routes = [path(rng, centers, bounds, j, inner) for j in range(n)]
    a, ra = render_paths(base, seed, centers, normal, routes)
    b, rb = render_paths(base, seed, centers, thin, routes)
    assert np.array_equal(a["empty"], b["empty"])
    other = np.arange(n) != focal
    fa, fb = [np.stack([motion_target(f) for f in z["clips"]]) for z in (a, b)]
    if min(
        m["iou"] for r in (ra, rb) for m in r["measures"]
    ) < 0.98 or not np.array_equal(fa[other], fb[other]):
        raise Reject("unmatched observed footprints")
    changed = (
        np.abs(a["clips"][other].astype(np.int16) - b["clips"][other]).max(-1) > 10
    )
    if changed[..., ~(fa[focal] | fb[focal])].any():
        raise Reject("appearance spillover")
    area = int(fb[focal].sum())
    shape = [float(elongation(f[focal])) for f in (fa, fb)]
    if not 24 <= area <= 70 or shape[1] < 6 or shape[0] >= 3:
        raise Reject("projected size and shape")
    return dict(
        compact=a["clips"],
        thin=b["clips"],
        **{k: a[k] for k in ("empty", "box", "hopper", "ring")},
    ), dict(
        seed=seed,
        n=n,
        focal=int(focal),
        vertical=bool(vertical),
        area=[int(fa[focal].sum()), area],
        elongation=shape,
    )


def run(root, c, stream, ranks):
    folder = root / f"cell-{c}"
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    bad = Counter()
    for rank in range(ranks):
        for n in range(2, 6):
            slot = rank * 4 + n - 2
            for attempt in range(500):
                seed = stream * 1000000 + c * 200000 + slot * 1000 + attempt
                try:
                    z, row = film(seed, c, n, (rank + n + c) % 2)
                except Reject as exc:
                    bad[str(exc)] += 1
                    continue
                np.savez_compressed(folder / f"{seed}.npz", **z)
                rows.append(dict(**row, attempt=attempt + 1))
                break
            else:
                raise RuntimeError((slot, dict(bad)))
    (folder / "manifest.json").write_text(
        json.dumps(dict(rows=rows, rejected=dict(bad))) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("c", type=int)
    p.add_argument("stream", type=int)
    p.add_argument("ranks", type=int)
    run(**vars(p.parse_args()))
