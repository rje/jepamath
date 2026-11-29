from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse, json
import numpy as np
from resize_lesson.geometry import feature
from scipy.spatial.distance import cdist
from site_choice_score import wins


def measures(path):
    with np.load(path) as z:
        keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
        blank = z["empty"]
        vals = []
        for im in z["frames"].reshape(24, 128, 128, 3):
            d = feature(im, blank, keep)
            d["area"] = np.array(
                [(keep & (abs(im.astype(np.int16) - blank).max(-1) > 10)).sum()]
            )
            vals.append(d)
    c = np.arange(8) // 4
    distinct = ~np.eye(8, dtype=bool)
    out = {}
    for k in vals[0]:
        x = np.stack([v[k] for v in vals]).reshape(8, 3, -1)
        out[k] = {}
        for j, arm in [(1, "fixed"), (2, "shifted")]:
            d = cdist(x[:, 0], x[:, j])
            out[k][arm] = {}
            for name, dist in [("forward", d), ("reverse", d.T)]:
                h = wins(dist - dist.diagonal()[:, None])
                out[k][arm][name] = [
                    h[mask].mean()
                    for mask in (
                        distinct,
                        distinct & (c[:, None] == 0),
                        distinct & (c[:, None] == 1),
                        distinct & (c[:, None] == c),
                        c[:, None] != c,
                    )
                ]
    return out


def audit(root, n):
    items = [
        (root / f"cell-{c}" / f"{r['seed']}.npz", r)
        for c in range(4)
        for r in json.loads((root / f"cell-{c}/manifest.json").read_text())["rows"]
    ]
    assert len(items) == len({r["seed"] for _, r in items}) == n
    with ProcessPoolExecutor(4) as pool:
        vals = list(pool.map(measures, [p for p, _ in items], chunksize=4))
    results = {
        k: {
            a: {
                dir: np.mean([v[k][a][dir] for v in vals], 0).tolist()
                for dir in ("forward", "reverse")
            }
            for a in ("fixed", "shifted")
        }
        for k in vals[0]
    }
    gains = (
        np.array(
            [
                [
                    np.sum(np.square(v["r1"])) > np.sum(np.square(v["r0"]))
                    for v in r["meta"]
                ]
                for _, r in items
            ]
        )
        .reshape(n, 2, 4)
        .mean((0, 2))
    )
    valid = all(
        0.45 <= x[0] <= 0.55 and all(0.4 <= p <= 0.6 for p in x[1:])
        for k in ("component_center", "area")
        for x in results[k]["shifted"].values()
    )
    valid = bool(
        valid
        and all(0.25 <= x <= 0.75 for x in gains)
        and results["component_center"]["fixed"]["forward"][0] > 0.85
    )
    out = dict(
        valid=valid,
        layouts=n,
        core_min=min(r["core"] for _, r in items),
        material_gains=gains.tolist(),
        order=["all", "three", "four", "same_count", "different_count"],
        measures=results,
    )
    (root / "audit.json").write_text(json.dumps(out, indent=2))
    print(n, valid, [(k, results[k]["shifted"]["forward"]) for k in results])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("n", type=int)
    a = p.parse_args()
    audit(a.root, a.n)
