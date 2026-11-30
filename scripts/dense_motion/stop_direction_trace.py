"""Identify which count errors an ideal one-direction change could recover."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from dense_motion.count_or_membership import cut
from dense_motion.group_consistency import correct
from dense_motion.learn_directional_motion import features
from dense_motion.localized_probes import read
from dense_motion.passive_contact_score import load_reader
from dense_motion.two_weak_probes import components


@torch.inference_mode()
def trace(home, panel):
    prefix = {522: 'removal', 523: 'order'}[panel]
    weights = home / 'additional-removal-lessons/results'
    heads = [load_reader(weights / f'{s}-extra-8000.pt') for s in (0, 1)]
    totals = [Counter(), Counter()]
    cases = defaultdict(list)
    folder = home / f'{prefix}-{panel}-lateral'
    files = sorted(folder.glob('*.pkl.gz'))
    assert len(files) + len(list(folder.glob('*.rejected'))) == 64
    for path in files:
        rows = read(path)['rows']
        needed = [set(), set()]
        per_layout = defaultdict(list)
        for (s, q, turn, end, world), r in rows.items():
            if q != 1:
                continue
            if (r['tr'] < 0).any() or not np.array_equal(r['tr'], rows[s, 0, turn, end, world]['tr']):
                needed[s].add('uncorrectable')
                continue
            scores = heads[s](torch.from_numpy(features(r))).numpy()
            pred = components(r['n'], r['pair'][scores > 0])[0]
            true = len(set(r['tr']))
            ordinary = correct(r, scores > 0)
            supplied, _ = cut(r, scores)
            if not ordinary:
                if not supplied:
                    needed[s].add('uncorrectable')
                else:
                    assert pred != true
                    needed[s].add('join' if pred > true else 'split')
            if len(r['tr']) == 4 and true in (2, 3):
                per_layout[s, true].append([pred < true, pred > true, pred == true and not ordinary, ordinary])
        for s, kinds in enumerate(needed):
            label = ('uncorrectable' if 'uncorrectable' in kinds else '+'.join(sorted(kinds)) or 'ordinary')
            totals[s][label] += 1
        for key, v in per_layout.items():
            cases[key].append(np.mean(v, axis=0))
    for c in totals:
        c['unverified'] = 64 - len(files)
    return dict(panel=panel, layouts=totals, intermediate_columns=['under','over','right_count_wrong_members','exact'],
                intermediate={f'{s}_{n}':np.mean(v,axis=0).tolist() for (s,n),v in cases.items()})


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    p.add_argument('panel', type=int, choices=(522, 523))
    args = p.parse_args()
    (args.root / f'{args.panel}-direction.json').write_text(json.dumps(trace(args.root.parent, args.panel), indent=2)+'\n')
