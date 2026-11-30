"""Measure same-origin negative pressure and simple correspondence cues in the rendered corpus."""

import argparse, hashlib, json
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.ndimage import center_of_mass, label
from scipy.spatial.distance import cdist
from inventory_static.model import read


def grouping(frames):
    tags = [
        hashlib.sha256(np.ascontiguousarray(img).tobytes()).digest() for img in frames
    ]
    return np.unique(tags, return_inverse=True)[1]


def run(root):
    scores = []
    mins = []
    counts = Counter()
    miss = Counter()
    distinct = np.triu_indices(8, 1)
    for f in sorted(root.glob("cell-*/manifest.json")):
        book = read(f)
        miss.update(book["rejected"])
        for r in book["rows"]:
            with np.load(f.parent / f"{r['seed']}.npz") as z:
                group = grouping(z["frames"][:, 0])
                assert sorted(np.bincount(group)) == [4, 4]
                keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
                vals = []
                for stock, ims in zip(r["stocks"], z["frames"], strict=True):
                    n = stock["count"]
                    counts[n] += 1
                    mins.append(stock["core"])
                    views = []
                    for im in ims:
                        m = (abs(im.astype(np.int16) - z["empty"]).max(-1) > 10) & keep
                        cc, _ = label(m, np.ones((3, 3)))
                        ids = np.flatnonzero(np.bincount(cc.ravel())[1:] >= 3) + 1
                        assert len(ids) == n
                        views.append([m.sum(), *np.mean(center_of_mass(m, cc, ids), 0)])
                    vals.append(views)
                x = np.array(vals)
                vec = []
                for feat in (slice(0, 1), slice(1, 3)):
                    dist = cdist(x[:, 1, feat], x[:, 2, feat])
                    parts = []
                    for d in (dist, dist.T):
                        margin = d - d.diagonal()[:, None]
                        parts.append(margin[~np.eye(8, dtype=bool)])
                    m = np.concatenate(parts)
                    vec.append(((m > 0) + 0.5 * (m == 0)).mean())
                same = group[distinct[0]] == group[distinct[1]]
                physical = np.array([v["count"] for v in r["stocks"]])
                assert np.array_equal(
                    same, physical[distinct[0]] == physical[distinct[1]]
                )
                scores.append([*vec, same.mean()])
    a = np.mean(scores, axis=0)
    v = dict(
        layouts=len(scores),
        stock_counts=dict(counts),
        min_core=min(mins),
        rejected=dict(miss),
        area_accuracy=float(a[0]),
        center_accuracy=float(a[1]),
        same_origin_fraction=float(a[2]),
        count_only_correspondence_ceiling=float(1 - a[2] / 2),
        cue_pass=bool(all(0.45 <= u <= 0.55 for u in a[:2])),
    )
    (root / "audit.json").write_text(json.dumps(v, indent=2))
    print(v)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    run(**vars(p.parse_args()))
