"""Measure which filmed physical partitions fixed proposals can express."""
import argparse
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

from dense_motion.localized_probes import read


@lru_cache(maxsize=None)
def partitions(n, k):
    """Enumerate canonical assignments to exactly k nonempty sets."""
    if n == 0:
        return ((),) if k == 0 else ()
    if k < 1 or k > n:
        return ()
    existing = (p + (g,) for p in partitions(n - 1, k) for g in range(k))
    new = (p + (k - 1,) for p in partitions(n - 1, k - 1))
    return (*existing, *new)


@lru_cache(maxsize=None)
def candidates(n, k, pairs):
    choices = np.array(partitions(n, k), dtype=int).reshape(-1, n)
    linked = []
    for groups in choices:
        components = list(range(n))
        for a, b in pairs:
            if groups[a] == groups[b]:
                old, new = components[a], components[b]
                components = [new if x == old else x for x in components]
        linked.append(len(set(components)) == k)
    return choices, np.array(linked)


def outcome(r):
    truth = r['tr']
    assert (truth >= 0).all()
    anchor = r['anchor']
    if (anchor < 0).any():
        return 'missing_anchor'
    same = truth[:, None] == truth
    if ((anchor[:, None] == anchor) & ~same).any():
        return 'shared_anchor'
    k = len(set(truth))
    if r['n'] < k:
        return 'too_few_regions'
    pairs = tuple(map(tuple, r['pair'].tolist()))
    groups, linked = candidates(r['n'], k, pairs)
    membership = groups[:, anchor, None] == groups[:, None, :]
    hit = membership @ r['ov'] >= .5*r['area']
    match = (hit == same).all(axis=(1, 2))
    if (match & linked).any():
        return 'possible'
    return 'missing_edge' if match.any() else 'overlap'


def audit(root, panel):
    source = root.parent / f'contact-passive-{panel}'
    ids, layout, query = [], {}, {}
    for file in sorted(source.glob(f'{panel}*.pkl.gz')):
        ids.append(int(file.name.split('.')[0]))
        counts = {}
        for (s,q,t,d,w), r in read(file)['rows'].items():
            counts.setdefault(f'{s}_{q}', Counter())[outcome(r)] += 1
        for key, count in counts.items():
            layout.setdefault(key, []).append(len(count) == 1 and 'possible' in count)
            query.setdefault(key, Counter()).update(count)
    assert len(set(ids)) == len(ids) == 64
    np.savez_compressed(root / f'{panel}.npz', ids=ids, **layout)
    report = {k:dict(possible=sum(v), impossible=len(v)-sum(v), queries=query[k]) for k,v in layout.items()}
    (root / f'{panel}.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    p.add_argument('panel', type=int)
    args = p.parse_args()
    args.root.mkdir(exist_ok=True)
    audit(args.root, args.panel)
