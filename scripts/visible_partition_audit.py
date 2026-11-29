"""Explore foreground alignment and a remaining size cue on the retired 103M panel."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import label
from jepatrain.placement_eval import intervals
from site_choice_score import wins


def choices(dist):
    d = dist.mean(-1)
    delta = d[:, :, 1, None, :] - d[:, :, 0, :, None]
    return wins(delta * np.array([1, -1])[:, None, None, None])


def layout(root, r):
    p = root / "scenes" / r["file"]
    if hashlib.sha256(p.read_bytes()).hexdigest() != r["sha256"]:
        raise ValueError("Image identity differs")
    with np.load(p) as z:
        frames = z["images"][1:, :, :, :, -1].reshape(40, 128, 128, 3)
        keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
        masks = (np.abs(frames.astype(np.int16) - z["empty"][-1]).max(-1) > 10) & keep
    values = []
    for idx, mask in enumerate(masks):
        cc, n = label(mask, np.ones((3, 3), bool))
        areas = np.bincount(cc.ravel(), minlength=n + 1)[1:]
        areas = np.sort(areas[areas >= 3])
        if len(areas) != 3 + idx // 20:
            raise ValueError("Changed endpoint reader")
        values.append([areas[0], areas[0] / (areas.sum() - areas[-1])])
    out = {}
    for name, v in zip(
        ("smallest_area", "smallest_over_total_except_largest"), np.array(values).T
    ):
        f = v.reshape(2, 4, 5)
        dist = np.abs(f[:, :, 0, None, None, None] - f[None, None, :, :, 1:])
        out[name] = choices(dist)
    packed = np.packbits(masks.reshape(2, 4, 5, -1), axis=-1)
    pop = np.array([int(k).bit_count() for k in range(256)], dtype=np.uint8)
    q = packed[:, :, 0, None, None, None]
    b = packed[None, None, :, :, 1:]
    overlap = pop[q & b].sum(-1) / pop[q | b].sum(-1)
    out["silhouette_overlap"] = choices(1 - overlap)
    return out


def stats(rows):
    return dict(
        three=intervals(rows[:, 0]),
        four=intervals(rows[:, 1]),
        balanced=intervals(rows.mean(1)),
    )


def agreement(a, b, w):
    sums = tuple((x * w).sum((-3, -2, -1)) for x in (a, b, a * b + (1 - a) * (1 - b)))
    data = np.stack(sums, axis=-1)

    def excess(z):
        ma, mb, agree = z[..., 0], z[..., 1], z[..., 2]
        return (agree - ma * mb - (1 - ma) * (1 - mb)).mean(-1)

    rng = np.random.default_rng(111)
    draws = np.concatenate(
        [
            excess(data[rng.integers(len(data), size=(200, len(data)))].mean(1))
            for _ in range(50)
        ]
    )
    return dict(
        observed=stats(sums[-1]),
        balanced_excess_over_class_marginals=[
            float(excess(data.mean(0))),
            *np.percentile(draws, [2.5, 97.5]).tolist(),
        ],
    )


def main(root, out):
    m = json.loads((root / "inputs/manifest.json").read_text())
    with np.load(root / "inputs/weights.npz") as z:
        w = z["weights"]
        if z["seeds"].tolist() != [r["seed"] for r in m["rows"]]:
            raise ValueError("Different weight order")
    with ProcessPoolExecutor(8) as pool:
        measures = list(pool.map(partial(layout, root), m["rows"], chunksize=2))
    cues = {k: np.stack([r[k] for r in measures]) for k in measures[0]}
    acc = {k: stats((b * w).sum((-3, -2, -1))) for k, b in cues.items()}
    match = {}
    for parent in ("plain0", "plain1"):
        rows = []
        for start in range(0, len(m["rows"]), 16):
            rows.extend(
                json.loads((root / f"results/{parent}-{start:03}.json").read_text())[
                    "rows"
                ]
            )
        if [r["seed"] for r in rows] != [r["seed"] for r in m["rows"]]:
            raise ValueError("Wrong model score ordering")
        match[parent] = {}
        for method in ("corresponding", "pooled"):
            a = np.stack([choices(np.asarray(r[method])) for r in rows])
            match[parent][method] = {k: agreement(a, b, w) for k, b in cues.items()}
    report = dict(
        exploratory=True,
        source=hashlib.sha256((root / "inputs/manifest.json").read_bytes()).hexdigest(),
        weights=m["weights"],
        layouts=len(measures),
        accuracy=acc,
        agreement_with_native=match,
    )
    out.write_text(json.dumps(report, indent=2))
    print(acc, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    main(a.root, a.out)
