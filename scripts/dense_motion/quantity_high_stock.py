"""Stage a matched-size replacement for half of the earlier tile-removal lessons."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np

from dense_motion.quantity_density_inputs import patch
from dense_motion.quantity_flat_tiles import PALETTES, movie


def sample(key):
    cell, index = key
    rng = np.random.default_rng([818, cell, index])
    empty = np.full((128, 128, 3), PALETTES[cell][0], dtype='u1')
    rows = []
    for n in (8, 9, 10):
        frames, remaining = movie(rng, n, cell, empty, remove_index=int(rng.integers(n)))
        for t in (0, 4):
            frame, reduced = frames[t], remaining[t]
            isolated, center = patch(frame, reduced, np.ones(empty.shape[:2], bool))
            changed = np.any(frame != reduced, axis=-1)
            assert np.array_equal(reduced[changed], empty[changed])
            y, x = np.rint(np.argwhere(abs(frame.astype('i2')-reduced).max(-1)>10).mean(0)).astype(int)
            views = []
            for image in (frame, reduced):
                contrast = abs(image.astype('i2')-empty).max(-1).clip(0,48).astype('u1')
                views.append(np.pad(contrast,16)[y:y+32,x:x+32])
            assert np.array_equal(views[0][isolated == 0], views[1][isolated == 0])
            rows.append((isolated, center, *views))
    return rows


def stage(home):
    folder = home / 'quantity-high-stock'
    dest = folder / 'upload'
    dest.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(4) as pool:
        records = list(pool.map(sample, [(c, i) for c in (0, 2) for i in range(32)]))
    fresh = list(zip(*(row for group in records for row in group)))
    keys = ('patches', 'centers', 'before', 'after')
    with np.load(home / 'quantity-context-density/upload/contexts.npz') as source:
        mixed = {k: source[k].copy() for k in keys}
    # Replace both endpoints of every other source movie, alternating parity by layout.
    layout, within = np.divmod(np.arange(768), 16)
    replace = ((within // 2 + layout) % 2 == 0)
    assert replace.sum() == 384
    for k, values in zip(keys, fresh):
        mixed[k][1, replace] = np.array(values)
    path = dest / 'contexts.npz'
    np.savez_compressed(path, **mixed)
    areas = (np.array(fresh[0]) > 10).sum((1, 2)).reshape(64, 3, 2)
    result = dict(qualified=True, layouts=64, totals=[8, 9, 10], endpoints_per_total=128,
                  area_quartiles_by_total=np.quantile(areas, [.25, .5, .75], axis=(0, 2)).T.tolist(),
                  sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    (folder / 'preflight.json').write_text(json.dumps(result, indent=2) + '\n')
    print(result, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('home', type=Path)
    stage(parser.parse_args().home.resolve())
