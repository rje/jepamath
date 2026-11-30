"""Measure unavoidable ambiguity within repeated views of the same starting layout."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import itertools
import json
from pathlib import Path

import numpy as np
from dense_motion.constant_movie_area import InvalidMovie, layout
from dense_motion.three_cap_assembly import Reject


def errors(observations, labels):
    groups = defaultdict(Counter)
    for observation, label in zip(observations, labels, strict=True):
        groups[observation][label] += 1
    return sum(sum(v.values()) - max(v.values()) for v in groups.values())


def measure(root, panel, cell, rank):
    cache = root / str(panel) / f'{cell}-{rank}.npz'
    if cache.exists():
        with np.load(cache) as data:
            tracks, membership = data['tracks'], data['membership']
    else:
        try:
            _, tracks, membership, _ = layout(root.parent, panel, cell, rank, observations=True)
        except (InvalidMovie, Reject):
            return None
        # Pixel centers have half-pixel coordinates. Store their exact integer doubles.
        doubled = np.rint(2 * tracks).astype(np.int16)
        np.testing.assert_array_equal(doubled / 2, tracks)
        tracks = doubled
        np.savez_compressed(cache, tracks=tracks, membership=membership)
    turns, worlds, frames, parts, _ = tracks.shape
    pairs = np.array(list(itertools.combinations(range(parts), 2)))
    labels = membership[:, pairs[:, 0]] == membership[:, pairs[:, 1]]
    truth = [v.tobytes() for v in labels]
    keys = []
    for turn in tracks:
        clips = []
        for clip in turn:
            clips.append(b''.join(frame[np.lexsort((frame[:, 1], frame[:, 0]))].tobytes() for frame in clip))
        keys.append(clips)
    single = errors(keys[0] + keys[1], truth * turns)
    paired = errors([tuple(sorted(key)) for key in zip(*keys)], truth) * turns
    start = errors([key[:parts * 2 * tracks.itemsize] for key in keys[0] + keys[1]], truth * turns)
    local_errors = 0
    for i, (a, b) in enumerate(pairs):
        rel = tracks[:, :, :, a] - tracks[:, :, :, b]
        rel -= rel[:, :, :1].copy()
        local_errors += errors([movie.tobytes() for movie in rel.reshape(-1, frames, 2)], labels[:, i].tolist() * turns)
    return dict(examples=turns * worlds, pairs=turns * worlds * len(pairs), first=start,
                single=single, both=paired, pair_conflicts=local_errors)


def assess(root, panel, pool):
    (root / str(panel)).mkdir(exist_ok=True)
    ranks = 16 if panel == 534 else 24
    futures = [pool.submit(measure, root, panel, c, rank) for c in range(4) for rank in range(ranks)]
    rows = [value for f in futures if (value := f.result()) is not None]
    totals = {k: sum(row[k] for row in rows) for k in rows[0]} if rows else {}
    complete = {k: sum(row[k] == 0 for row in rows) for k in ('first', 'single', 'both', 'pair_conflicts')}
    result = dict(panel=panel, layouts=len(rows), totals=totals, conflict_free_layouts=complete)
    (root / f'{panel}.json').write_text(json.dumps(result, indent=2) + '\n')
    return complete['single']


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    with ProcessPoolExecutor(8) as pool:
        qualified = [assess(args.root, panel, pool) >= 90 for panel in (509, 511)]
        if all(qualified):
            assess(args.root, 534, pool)
