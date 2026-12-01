"""Locate native whole-layout failures in the proposal, track, or grouping stage."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from dense_motion.constant_area_fit import PairReader
from dense_motion.group_consistency import correct
from dense_motion.native_forecast_groups import banks, rows_for
from dense_motion.passive_proposal_ceiling import outcome

CATEGORIES = ('correct', 'impossible', 'missing_tracks_only', 'stable_tracks_only',
              'mixed_tracking', 'unverified')


def category(reasons):
    if reasons == {'correct'}:
        return 'correct'
    if reasons - {'correct', 'missing', 'stable'}:
        return 'impossible'
    misses = reasons - {'correct'}
    if len(misses) > 1:
        return 'mixed_tracking'
    return 'missing_tracks_only' if misses == {'missing'} else 'stable_tracks_only'


@torch.inference_mode()
def assess(root, panel):
    trained = root.parent/'native-forecast-groups'
    heads = []
    for seed in (0, 1):
        reader = PairReader()
        reader.load_state_dict(torch.load(trained/'results'/f'{seed}-forecast.pt',
                                          map_location='cpu', weights_only=True))
        heads.append(reader.eval())
    flag = np.zeros((96, 2, 2), bool)
    layouts = defaultdict(Counter)
    queries = defaultdict(Counter)
    for i in range(96):
        cell, rank = divmod(i, 24)
        ident = panel*1000000 + cell*200000 + rank*1000
        f = banks(root, panel)/f'{ident}.pkl.gz'
        if not f.exists():
            assert f.with_name(f'{ident}.rejected').exists()
        rows = rows_for(f) if f.exists() else None
        reasons = defaultdict(set)
        if rows:
            for (seed, coat, turn, end, world), row in rows.items():
                x = row['single_forecast'][0]
                edges = heads[seed](torch.from_numpy(x)).numpy() > 0
                if correct(row, edges):
                    reason = 'correct'
                else:
                    reason = outcome(row)
                    if reason == 'possible':
                        assert len(x) == 0 or np.unique(x[:, -1]).size == 1
                        reason = 'stable' if len(x) and x[0, -1] else 'missing'
                reasons[seed, coat].add(reason)
                num = len(set(row['tr']))
                queries[f'{seed}_{coat}_{end}_{num}'][reason] += 1
        for seed, coat in np.ndindex(2, 2):
            label = category(reasons[seed, coat]) if rows else 'unverified'
            layouts[f'{seed}_{coat}'][label] += 1
            flag[i, seed, coat] = label == 'correct'
    with np.load(trained/f'{panel}-layouts.npz') as saved:
        np.testing.assert_array_equal(flag, saved['complete'][..., 0])
    assert all(sum(counter.values()) == 96 for counter in layouts.values())
    out = dict(panel=panel, categories=CATEGORIES, layouts=layouts,
               query_axes=['seed', 'coat', 'endpoint', 'physical_count'], query_reasons=queries)
    (root/f'{panel}.json').write_text(json.dumps(out, indent=2)+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    p.add_argument('panel', type=int, choices=(509, 511))
    args = p.parse_args()
    assess(args.root, args.panel)
