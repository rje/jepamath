"""Build training examples for local cargo evidence from matched filmed experiences."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import hashlib
import json

import numpy as np

OFFSETS = np.array([(dy, dx) for dy in (-2, 0, 2) for dx in (-2, 0, 2)]
                   + [(-5, 0), (5, 0), (0, -5), (0, 5)], dtype=np.int32)


def changed(image, reference, threshold):
    # uint8 subtraction could wrap.
    return np.any(np.abs(image.astype(np.int16) - reference.astype(np.int16)) > threshold, axis=-1)


def features(image, reference, y, x):
    yy = np.clip(y[:, None] + OFFSETS[:, 0], 0, image.shape[0] - 1)
    xx = np.clip(x[:, None] + OFFSETS[:, 1], 0, image.shape[1] - 1)
    return np.concatenate([image[yy, xx], reference[yy, xx]], axis=-1).reshape(len(y), 78)


def sample(image, initial, roi, teacher, control, rng):
    active = changed(image, initial, 4) & roi
    y, x = np.nonzero(active)
    if not len(y):
        return None
    truth, shuffled = teacher[y, x], control[y, x]
    # Both arms use the same examples. Include difficult cargo-sized features
    # and some of the more numerous moving-hardware/background pixels.
    selections = []
    for category, limit in ((truth | shuffled, 48), (~(truth | shuffled), 64)):
        indices = np.flatnonzero(category)
        if len(indices):
            selections.append(rng.choice(indices, size=min(limit,len(indices)), replace=False))
    keep = np.concatenate(selections)
    return features(image, initial, y[keep], x[keep]), np.stack([truth[keep], shuffled[keep]], axis=1)


def prepare(task):
    source, destination, row = task
    path = source / row['file']
    if hashlib.sha256(path.read_bytes()).hexdigest() != row['sha256']:
        raise ValueError('Changed training movie')
    with np.load(path) as z:
        movie = z['queries']
        gallery = z['alternatives'].reshape(4, 4, 4, 128, 128, 3)
        box = z['box'].repeat(8, 0).repeat(8, 1) & ~z['hopper']
        air = ~(box | z['hopper'])
    rng = np.random.default_rng([row['seed'], 129])
    groups = [[], []]
    # Randomly re-pair the first excursion while retaining the second.
    # The permutation applies to every size and both training targets.
    flips = rng.integers(2, size=2) * 2
    alternate = [h ^ int(flips[h % 2]) for h in range(4)]
    for size in range(3):
        for h in range(4):
            first = movie[size,h,0]
            for t in rng.choice(51, size=16, replace=False):
                empty = movie[size,0,t]
                image = movie[size,h,t]
                item = sample(image, first, air, changed(image, empty, 12),
                              changed(movie[size,alternate[h],t], empty, 12), rng)
                if item is not None:
                    groups[0].append(item)
    first = movie[1,0,0]
    for h in range(4):
        for jitter in range(4):
            empty = gallery[0,jitter,-1]
            image = gallery[h,jitter,-1]
            item = sample(image, first, box, changed(image, empty, 12),
                          changed(gallery[alternate[h],jitter,-1], empty, 12), rng)
            if item is not None:
                groups[1].append(item)
    out = {}
    for key, rows in zip(('flight','ending'), groups):
        out[key + '_x'] = np.concatenate([entry[0] for entry in rows])
        out[key + '_y'] = np.concatenate([entry[1] for entry in rows])
    dest = destination / f"witness-{row['seed']}.npz"
    np.savez_compressed(dest, **out)
    return dict(seed=row['seed'],file=dest.name,source_sha256=row['sha256'],
                sha256=hashlib.sha256(dest.read_bytes()).hexdigest())


if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('study',type=Path);p.add_argument('destination',type=Path)
    a=p.parse_args();a.destination.mkdir(parents=True,exist_ok=True)
    rows=[row for row in json.loads((a.study/'manifest.json').read_text()) if row['file'].startswith('train/')]
    assert len(rows)==128
    with ProcessPoolExecutor(max_workers=6) as pool:
        manifest=list(pool.map(prepare,[(a.study,a.destination,row) for row in rows]))
    (a.destination/'fit-panel.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('Prepared localized training supervision on',len(manifest),'layouts',flush=True)
