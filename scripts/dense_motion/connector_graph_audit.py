"""Bound achievable marked-lift forecasts under the actual detector regions and candidate graph."""
import argparse
from collections import Counter
from pathlib import Path
import json
import numpy as np
from dense_motion.connector_coat_data import label_graph


def reason(p, a, overlap, area, truth, y):
    if np.any(truth < 0):
        return 'unverified lift'
    if np.any(a < 0):
        return 'query outside regions'
    if np.any(2*overlap.sum(0) < area):
        return 'insufficient cap coverage'
    if np.any((a[:, None] == a) & (truth[:, None] != truth)):
        return 'query anchors merged across groups'
    def exact(join):
        return label_graph(len(overlap), p, join, a, overlap, area, truth)
    if exact(y == 0):
        return 'filmed removal solves'
    if len(p) > 16:
        return 'search limit'
    for bits in range(1 << len(p)):
        if exact((bits & (1 << np.arange(len(p)))) != 0):
            return 'different pair decisions solve'
    return 'no possible edge choices solve'


def evaluate(root, s):
    result = {}
    data = {}
    for q in (0, 1):
        hist = Counter()
        layouts = []
        for c in range(4):
            f = np.load(root/f'{c}.npz')
            for ident in f['ids']:
                reasons = []
                worlds = f['world']
                worlds = worlds[(worlds[:, 0] == ident) & (worlds[:, 1] == s) & (worlds[:, 2] == q)]
                with np.load(root/f'scene-{ident}.npz') as z:
                    for row in worlds:
                        pre = f'{s}_{q}_{int(row[3])}_{int(row[4])}_'
                        r = reason(*[z[pre+k] for k in ('pair', 'anchor', 'ov', 'area', 'truth', 'y')]) if row[7] else 'unverified lift'
                        reasons.append(r)
                        hist[r] += 1
                layouts.append(set(reasons))
        result[q] = dict(worlds=hist, layouts=len(layouts),
                         any_layout={r: sum(r in a for a in layouts) for r in hist},
                         possible=sum(a <= {'filmed removal solves', 'different pair decisions solve'} for a in layouts),
                         unresolved=sum('search limit' in a for a in layouts))
        data[q] = [sorted(a) for a in layouts]
    (root/f'graph-{s}.json').write_text(json.dumps(result, indent=2)+'\n')
    (root/f'graph-layouts-{s}.json').write_text(json.dumps(data)+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    p.add_argument('seed', type=int)
    args = p.parse_args()
    evaluate(args.root, args.seed)
