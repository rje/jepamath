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
    calibrated = panel == 564
    n = 64 if calibrated else 96
    cutoffs = [0., 0.]
    folder = banks(root, panel)
    if calibrated:
        calibration = root.parent/'native-strong-calibration'
        cutoffs = json.loads((calibration/'training.json').read_text())['pooled']
        folder = root.parent/f'native-strong-rotation-{panel}'
    flag = np.zeros((n, 2, 2), bool)
    layouts = defaultdict(Counter)
    queries = defaultdict(Counter)
    for i in range(n):
        cell, rank = divmod(i, n//4)
        ident = panel*1000000 + cell*200000 + rank*1000
        f = folder/f'{ident}.pkl.gz'
        if not f.exists():
            assert f.with_name(f'{ident}.rejected').exists()
        rows = rows_for(f) if f.exists() else None
        reasons = defaultdict(set)
        if rows:
            for (seed, coat, turn, end, world), row in rows.items():
                x = row['single_forecast'][0]
                edges = heads[seed](torch.from_numpy(x)).numpy() > cutoffs[seed]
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
    if calibrated:
        with np.load(calibration/f'{panel}-thresholds.npz') as saved:
            for s, cutoff in enumerate(cutoffs):
                idx, = np.flatnonzero(saved['grid'] == cutoff)
                np.testing.assert_array_equal(flag[:,s], saved['complete'][:,s,:,idx])
    else:
        with np.load(trained/f'{panel}-layouts.npz') as saved:
            np.testing.assert_array_equal(flag, saved['complete'][..., 0])
    assert all(sum(counter.values()) == n for counter in layouts.values())
    out = dict(panel=panel, categories=CATEGORIES, layouts=layouts,
               query_axes=['seed', 'coat', 'endpoint', 'physical_count'], query_reasons=queries)
    if calibrated:
        def overlap(a,b):
            return dict(both=int((a & b).sum()),first_only=int((a & ~b).sum()),
                        second_only=int((~a & b).sum()),neither=int((~a & ~b).sum()))
        out['seed_overlap_by_paint']={q:overlap(flag[:,0,q],flag[:,1,q]) for q in (0,1)}
        out['paint_overlap_by_seed']={s:overlap(flag[:,s,0],flag[:,s,1]) for s in (0,1)}
    (root/f'{panel}.json').write_text(json.dumps(out, indent=2)+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    p.add_argument('panel', type=int, choices=(509, 511, 564))
    args = p.parse_args()
    assess(args.root, args.panel)
