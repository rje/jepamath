"""Score paired physical size interventions and cross-camera first-image area controls."""
import argparse
import json
from pathlib import Path

import numpy as np
from learned_contributions.evaluate import draws
from motion_grouping.analyze import describe

COUNTS = np.array([1, 2, 2, 3])


def thresholds(x, y):
    best_hits = -1
    for sign in (1, -1):
        values, bins = np.unique(sign * x, return_inverse=True)
        cuts = np.r_[-np.inf, values]
        cumulative = np.stack([np.r_[0, np.bincount(bins, weights=y == k, minlength=len(values)).cumsum()]
                               for k in (1, 2, 3)])
        left = cumulative[0] - cumulative[1]
        right = cumulative[1] - cumulative[2] + cumulative[2, -1]
        hits = left[:, None] + right
        hits[np.tril_indices(len(cuts), -1)] = -1
        i, j = np.unravel_index(hits.argmax(), hits.shape)
        if hits[i, j] > best_hits:
            best_hits = hits[i, j]
            best = sign, cuts[i], cuts[j]
    return best


def scale_scores(root, tag):
    sizes = [root / name for name in ('small', 'large')]
    stats = {}
    sampled = draws(4,16,419883)
    data, material, ids = [], [], []
    for folder in sizes:
        cells = [np.load(folder / f'cell-{c}.npz') for c in range(4)]
        data.append(np.concatenate([cell['image_area'] for cell in cells]))
        material.append(np.concatenate([cell['material'] for cell in cells]))
        ids.append(np.concatenate([cell['ids'] for cell in cells]))
    np.testing.assert_array_equal(ids[0], ids[1])
    assert len(np.unique(ids[0])) == 64
    stats['material_max_within_layout_difference'] = float(np.ptp(np.array(material).reshape(2,64,20,4), axis=2).max())
    ratios = material[1] / material[0]
    stats['large_small_ratios'] = ratios.mean((0,1,2)).tolist()
    pred = {}
    readers = [np.load(folder / f'{tag}-layouts.npz') for folder in sizes]
    assert set(readers[0].files) == set(readers[1].files)
    for key in readers[0]:
        if key == 'assembly_ids':
            np.testing.assert_array_equal(readers[0][key],ids[0])
            np.testing.assert_array_equal(readers[1][key],ids[1])
        elif key.startswith('assembly_'):
            pred[key] = np.stack([r[key] for r in readers])
    features = np.stack(data)
    for k, name in enumerate(('cap_pixels', 'foreground_pixels', 'bounding_area')):
        x = features[..., k]
        y = np.broadcast_to(COUNTS, x.shape)
        out = np.zeros_like(y)
        for c in range(4):
            held = np.arange(64) // 16 == c
            sign, a, b = thresholds(x[:, ~held].ravel(), y[:, ~held].ravel())
            value = sign * x[:, held]
            out[:, held] = 1 + (value > a).astype(int) + (value > b).astype(int)
        pred[name] = out
    methods = {}
    for name, p in pred.items():
        hit = p == COUNTS
        both = [describe(col, sampled) for col in hit.all(axis=0).T]
        same = [describe(col, sampled) for col in (p[0] == p[1]).T]
        methods[name] = dict(both_correct=both, unchanged=same,
                             invariant=all(x[0]>=.85 for x in both) and all(x[0]>=.90 for x in same),
                             direct=[describe(h.mean(1), sampled) for h in hit],
                             all_worlds=[describe(h.all(1), sampled) for h in hit])
    stats['methods'] = methods
    (root / f'{tag}-scale-results.json').write_text(json.dumps(stats, indent=2)+'\n')


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    p.add_argument('tag', choices=['initial','interim','long','lesson-radius-16'])
    a=p.parse_args()
    scale_scores(a.root,a.tag)
