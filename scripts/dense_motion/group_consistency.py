"""Check whether transitive closure overrides opposing pair evidence."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from dense_motion.connector_coat_data import label_graph
from dense_motion.learn_directional_motion import features, frozen_readers
from dense_motion.localized_probes import read
from dense_motion.passive_proposal_ceiling import candidates
from dense_motion.two_weak_probes import components


def decode(n, pairs, logits):
    original = logits > 0
    _, group = components(n, pairs[original])
    a, b = pairs.T
    inside = group[a] == group[b]
    conflict = bool((inside & (logits < 0)).any())
    if not conflict:
        return original, original, False
    pairs_key = tuple(map(tuple, pairs.tolist()))
    best, best_score = original, logits[inside].sum(dtype=np.float64)
    for k in range(n, 0, -1):
        labels, connected = candidates(n, k, pairs_key)
        labels = labels[connected]
        if not len(labels):
            continue
        membership = labels[:, a] == labels[:, b]
        scores = membership @ logits.astype(np.float64)
        i = scores.argmax()
        if scores[i] > best_score + 1e-9:
            best, best_score = membership[i], scores[i]
    return original, best, True


def correct(row, edges):
    truth = row['tr']
    n, pairs = row['n'], row['pair']
    return components(n, pairs[edges])[0] == len(set(truth)) and label_graph(
        n, pairs, edges, row['anchor'], row['ov'], row['area'], truth)


@torch.inference_mode()
def audit(home, panel, motion):
    lesson = home / 'directional-lesson-517'
    source = home / f'passive-directions-{panel}-{motion}'
    archive = lesson if panel == 517 else home / 'unseen-angle-518'
    models = frozen_readers(lesson, lesson/'results')
    stats = {}
    with np.load(archive/motion/'layouts.npz') as saved:
        ids = list(saved['ids'])
        assert len(set(ids)) == len(ids) == 64
        for ident in ids:
            rows = read(source/f'{ident}.pkl.gz')['rows']
            obs = {}
            for (s,q,t,d,w), row in rows.items():
                assert (row['tr'] >= 0).all() and np.array_equal(row['tr'],rows[s,1-q,t,d,w]['tr'])
                logits = models[s,'mixed_vector'](torch.from_numpy(features(row))).numpy()
                edges, revised, conflict = decode(row['n'], row['pair'], logits)
                before = correct(row, edges)
                changed = not np.array_equal(edges, revised)
                after = correct(row, revised) if changed else before
                obs.setdefault(f'{s}_{q}', []).append((before, after, before or conflict, conflict, changed))
            for key, outcomes in obs.items():
                arr = np.array(outcomes, dtype=bool)
                original, revised, limit = arr[:,:3].all(0)
                assert original == saved[key+'_mixed_vector'][ids.index(ident),0]
                tally = stats.setdefault(key, dict(queries=0, conflicting_queries=0, changed_queries=0,
                    original=0, revised=0, optimistic=0, gains=0, losses=0))
                for name, value in zip(tally, (len(arr),sum(arr[:,3]),sum(arr[:,4]),original,revised,limit,
                                               revised and not original, original and not revised)):
                    tally[name] += int(value)
    return stats


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('destination', type=Path)
    p.add_argument('panel', type=int)
    p.add_argument('motion')
    a = p.parse_args()
    out = audit(a.destination.parent, a.panel, a.motion)
    (a.destination/f'{a.panel}-{a.motion}.json').write_text(json.dumps(out, indent=2)+'\n')
