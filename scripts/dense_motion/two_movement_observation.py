"""Compare a second movement with same-movement replay and a wrong-configuration film."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from dense_motion.group_consistency import correct
from dense_motion.learn_directional_motion import features
from dense_motion.localized_probes import read
from dense_motion.passive_contact_score import load_reader


def start_pairs(row):
    found = {}
    for i, ends in enumerate(row['start']):
        a, b = sorted(map(int, ends))
        if a < 0 or a == b:
            continue
        key = (a, b)
        found[key] = i if key not in found else None
    return {k: i for k, i in found.items() if i is not None}


@torch.inference_mode()
def assess(root, panel):
    home = root.parent
    n = 96 if panel in (511, 512) else 64
    heads = [load_reader(home/'additional-removal-lessons/results'/f'{s}-extra-8000.pt') for s in (0, 1)]
    motions = ('radial', 'lateral')
    values = np.zeros((n, 2, 2, 2, 4), dtype=bool)
    coverage = np.zeros((2, 2, 2, 2), dtype=int)
    flips = np.zeros((2, 2, 2, 2), dtype=int)
    verified = 0
    for index in range(n):
        c, rank = divmod(index, n//4)
        ident = panel*1000000 + 200000*c + 1000*rank
        paths = [home/f'stopping-{panel}-{m}'/f'{ident}.pkl.gz' for m in motions]
        if any(not p.exists() for p in paths):
            assert all(p.exists() or p.with_name(f'{ident}.rejected').exists() for p in paths)
            continue
        first, second = (read(p) for p in paths)
        assert first['starts'] == second['starts'] and first['scale_choices'] == second['scale_choices']
        for k in first['pixels']:
            np.testing.assert_array_equal(first['pixels'][k], second['pixels'][k])
        rows = [first['rows'], second['rows']]
        assert rows[0].keys() == rows[1].keys()
        if any((v['tr'] < 0).any() or not np.array_equal(v['tr'], rows[1][k]['tr']) or
               not np.array_equal(v['tr'], rows[0][k[0],1-k[1],*k[2:]]['tr']) for k, v in rows[0].items()):
            continue
        verified += 1
        values[index] = True
        scores = [{k: heads[k[0]](torch.from_numpy(features(v))).numpy() for k,v in bank.items()} for bank in rows]
        lookup = [{k: start_pairs(v) for k,v in bank.items()} for bank in rows]
        worlds = sorted({k[-1] for k in rows[0]})
        assert len(worlds) > 1 and worlds == list(range(len(worlds)))
        for j, bank in enumerate(rows):
            for k, row in bank.items():
                s, q, turn, end, w = k
                forward = (s, q, turn, 0, w)
                wrong = (s, q, turn, 0, (w+1)%len(worlds))
                keys = [(j,k), (j,forward), (1-j,forward), (1-j,wrong)]
                maps = [lookup[a][b] for a,b in keys]
                match = sorted(set.intersection(*(set(d) for d in maps)))
                raw = scores[j][k]
                augmented = [raw.copy() for _ in range(3)]
                if match:
                    dest = [maps[0][key] for key in match]
                    for arm, (m, query) in enumerate(keys[1:]):
                        source = [maps[arm+1][key] for key in match]
                        augmented[arm][dest] = .5 * (raw[dest]+scores[m][query][source])
                if end == 0:
                    np.testing.assert_array_equal(raw, augmented[0])
                coverage[j,s,q] += [len(match),len(raw)]
                answers = np.array([correct(row, v>0) for v in (raw,*augmented)])
                values[index,j,s,q] &= answers
                flips[j,s,q] += [answers[2] and not answers[1], answers[1] and not answers[2]]
    boot = np.random.default_rng(panel).integers(n,size=(10000,n))
    def summarize(arr):
        out = dict(complete=arr.sum(0).tolist())
        for i, arm in ((0,'usual'),(1,'replay'),(3,'wrong')):
            diff = arr[:,2].astype(int)-arr[:,i]
            out['vs_'+arm] = [int(diff.sum()), *np.quantile(diff[boot].sum(1),[.025,.975]).tolist()]
        return out
    stats = {}
    for m,s,q in np.ndindex(2,2,2):
        v = summarize(values[:,m,s,q])
        v.update(coverage=coverage[m,s,q].tolist(),query_gains_losses_vs_replay=flips[m,s,q].tolist())
        stats[f'{motions[m]}_{s}_{q}'] = v
    passed = verified >= int(np.ceil(n*.9375)) and (coverage[:,:,:,0] >= .8*coverage[:,:,:,1]).all()
    for s in (0,1):
        side = stats[f'lateral_{s}_1']
        passed &= min(side['vs_replay'][0], side['vs_usual'][0]) >= 6 and side['vs_replay'][1] > 0 and side['vs_wrong'][0] >= 3
        for key in (f'radial_{s}_1',f'lateral_{s}_0'):
            passed &= min(stats[key]['vs_'+arm][0] for arm in ('usual','replay')) >= -3
    return dict(panel=panel,layouts=n,verified=verified,order=['ordinary','same_motion_replay','two_movements','wrong_movie'],
                results=stats,joint={f'{s}_{q}':summarize(values[:,:,s,q].all(1)) for s,q in np.ndindex(2,2)},qualifies=bool(passed))


if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('panel',type=int,choices=(511,512,525))
    a=p.parse_args()
    (a.root/f'{a.panel}.json').write_text(json.dumps(assess(a.root,a.panel),indent=2)+'\n')
