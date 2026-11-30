"""Check the material and position interventions from saved RGB and removal masks."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.ndimage import label


def audit(root, cells, per_pair):
    ids, gaps, cores, qtiles = set(), [], [], []
    rejected = Counter()
    for c in range(cells):
        folder = root / f"cell-{c}"
        records = json.loads((folder / "manifest.json").read_text())
        rejected.update(records["rejections"])
        rows = records["rows"]
        assert Counter(r["pair"] for r in rows) == {i: per_pair for i in range(4)}
        for r in rows:
            assert r["seed"] not in ids and r["pair"] == r["seed"] % 4
            ids.add(r["seed"])
            g = np.array(r["gaps"])
            assert g.shape == (4, 4) and (g[::2] >= 5).all() and (g[1::2] <= 3).all()
            gaps.append(g)
            cores.append(r["minimum_core"])
            with np.load(folder / f'{r["seed"]}.npz') as z:
                im, ref = z["frames"], z["reference"]
                keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
                assert im.shape == (4, 4, 128, 128, 3) and ref.shape == (
                    4,
                    4,
                    6,
                    128,
                    128,
                )
                assert (ref.sum(2) <= 1).all() and not (ref & ~keep).any()
                for p in range(4):
                    for k, n in enumerate((5, 5, 6, 6)):
                        masks = ref[p, k, :n]
                        assert not ref[p, k, n:].any()
                        assert all(label(m, np.ones((3, 3)))[1] == 1 for m in masks)
                        assert label(masks.any(0), np.ones((3, 3)))[1] == n
                        union = (masks | ref[0, k, :n]).sum((1, 2))
                        qtiles.extend((masks & ref[0, k, :n]).sum((1, 2)) / union)
                        if p in (1, 3):
                            delta = abs(im[p, k].astype(np.int16) - im[p - 1, k]).max(
                                -1
                            )
                            assert (delta[masks.any(0)] > 10).any()
                    for k in (0, 1):
                        assert np.array_equal(ref[p, k, :5], ref[p, k + 2, :5])
                    for k in (0, 2):
                        assert np.array_equal(ref[p, k, 1:], ref[p, k + 1, 1:])
                assert (
                    abs(im[0, 0].astype(np.int16) - im[2, 0]).max(-1)[keep] > 10
                ).mean() > 0.2
    assert len(ids) == cells * 4 * per_pair and min(cores) >= 8
    out = dict(
        layouts=len(ids),
        images=len(ids) * 16,
        minimum_core=min(cores),
        median_gap_by_condition_palette=np.median(gaps, 0).tolist(),
        minimum_cross_appearance_iou=min(qtiles),
        rejections=dict(rejected),
    )
    (root / "audit.json").write_text(json.dumps(out, indent=2))
    print(out, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("cells", type=int)
    p.add_argument("per_pair", type=int)
    audit(**vars(p.parse_args()))
