"""Pool frozen decisions for region pairs tracked to the same visible start."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from dense_motion.group_consistency import correct
from dense_motion.learn_directional_motion import features, frozen_readers
from dense_motion.localized_probes import read


def combine(views):
    indexed = defaultdict(list)
    scores = {key: np.array(logits,copy=True) for key, (pairs, logits) in views.items()}
    mixed = {key: np.zeros(len(logits), bool) for key, (pairs, logits) in views.items()}
    matched = 0
    for key, (pairs, logits) in views.items():
        ids = [tuple(sorted(pair)) for pair in pairs]
        frequency = Counter(ids)
        for i, pair in enumerate(ids):
            if pair[0] >= 0 and pair[0] != pair[1] and frequency[pair] == 1:
                indexed[pair].append((key, i))
    for group in indexed.values():
        if len(group) < 2:
            continue
        vals = np.array([views[key][1][i] for key,i in group], np.float64)
        mean = vals.mean()
        conflicting = (vals > 0).any() and (vals <= 0).any()
        matched += len(group)
        for key, i in group:
            scores[key][i] = mean
            mixed[key][i] = conflicting
    return scores, mixed, matched


@torch.inference_mode()
def audit(home, motion):
    lesson = home/'directional-lesson-517'
    models = frozen_readers(lesson,lesson/'results')
    source = home/f'passive-directions-518-{motion}'
    results = defaultdict(Counter)
    with np.load(home/'unseen-angle-518'/motion/'layouts.npz') as saved:
        assert len(set(saved['ids'])) == len(saved['ids']) == 64
        for j, ident in enumerate(saved['ids']):
            rows = read(source/f'{ident}.pkl.gz')['rows']
            views = defaultdict(dict)
            layout = defaultdict(list)
            for (s,q,t,d,w),r in rows.items():
                assert (r['tr'] >= 0).all() and np.array_equal(r['tr'], rows[s,1-q,t,d,w]['tr'])
                logits = models[s,'mixed_vector'](torch.from_numpy(features(r))).numpy()
                views[s,q,w][t,d] = (r['start'], logits)
            for (s,q,w), subset in views.items():
                assert len(subset) == 4
                scores, mixed, matched = combine(subset)
                reversed_scores = combine(dict(reversed(list(subset.items()))))[0]
                key = f'{s}_{q}'
                stat = results[key]
                stat['matched'] += matched
                for (t,d),(pairs,logits) in subset.items():
                    r = rows[s,q,t,d,w]
                    changed = (scores[t,d] > 0) != (logits > 0)
                    np.testing.assert_array_equal(scores[t,d],reversed_scores[t,d])
                    assert not (changed & ~mixed[t,d]).any()
                    before = correct(r, logits > 0)
                    after = correct(r, scores[t,d] > 0) if changed.any() else before
                    layout[key].append((before, after, before or mixed[t,d].any()))
                    stat['edges'] += len(logits)
                    stat['disagreeing'] += int(mixed[t,d].sum())
                    stat['changed'] += int(changed.sum())
            for key, obs in layout.items():
                before, after, limit = np.asarray(obs).all(0)
                assert before == saved[key+'_mixed_vector'][j,0]
                results[key].update(original=int(before), pooled=int(after), optimistic=int(limit),
                                    gains=int(after and not before), losses=int(before and not after))
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('destination',type=Path)
    parser.add_argument('motion')
    args = parser.parse_args()
    out = audit(args.destination.parent,args.motion)
    (args.destination/f'{args.motion}.json').write_text(json.dumps(out,indent=2)+'\n')
