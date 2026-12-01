"""Package witnessed labels and evaluate each bank with weights fitted on the other."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import gzip
import hashlib
import json
from pathlib import Path
import pickle

import numpy as np
import torch

from dense_motion.group_consistency import correct
from dense_motion.two_weak_probes import components
from dense_motion.repaint_folded_fit import HEADS, LOCK, make_head


def load_rows(path):
    with gzip.open(path, 'rb') as f:
        return pickle.load(f)


def prepare(root):
    quality = json.loads((root/'quality.json').read_text())
    assert all(q['qualifies'] for q in quality.values())
    upload = root / 'upload'
    upload.mkdir(exist_ok=True)
    lock = {}
    for panel in (612, 614):
        paths = sorted((root/str(panel)).glob('*.pkl.gz'))
        assert len(paths) == quality[str(panel)]['verified']
        bank = {(s,y):[] for s in (0,1) for y in ('possible','active')}
        for path in paths:
            rows = load_rows(path)
            for (s, target), layouts in bank.items():
                fields = ('x','active_y') if target == 'active' else ('prior_x','prior_y')
                xs, ys = [], []
                for (_,_,_,_,seed,_,_), r in rows.items():
                    if s != seed:
                        continue
                    x,y = (r[k] for k in fields)
                    known = np.isfinite(y)
                    xs.append(x[known])
                    ys.append(y[known])
                if any(len(y) for y in ys):
                    layouts.append((np.concatenate(xs),np.concatenate(ys)))
        for (s,target), layouts in bank.items():
            x,y = map(np.concatenate, zip(*layouts))
            idx = int(target=='active')
            expected = quality[str(panel)]['candidates_negative_positive'][s][idx][1:]
            np.testing.assert_array_equal(np.bincount(y.astype(int), minlength=2), expected)
            count = np.array([len(v) for _, v in layouts])
            file = upload / f'{panel}-{s}-{target}.npz'
            np.savez_compressed(file, x=x, y=y, count=count)
            lock[file.name] = hashlib.sha256(file.read_bytes()).hexdigest()
    Path(__file__).with_name(LOCK).write_text(json.dumps(lock, indent=2)+'\n')


@lru_cache(maxsize=24)
def trained(root, banks, seed, name):
    nets = []
    for panel in banks:
        net = make_head(name)
        net.load_state_dict(torch.load(root/'results'/f'{panel}-{seed}-{name}.pt',
                                       map_location='cpu', weights_only=True))
        nets.append(net.eval())
    return nets


@torch.inference_mode()
def evaluate(path, banks):
    torch.set_num_threads(1)
    rows = load_rows(path)
    flags = np.ones((2,2,2,2,5), bool)
    tally = np.zeros((*flags.shape, 4), int)
    counterfactuals = np.zeros((*flags.shape, 4),int)
    worlds = {}
    for s in (0,1):
        group = [(key,r) for key,r in rows.items() if key[4]==s]
        ends = np.cumsum([len(r['pair']) for _,r in group])[:-1]
        decisions = []
        for name in HEADS:
            x = torch.from_numpy(np.concatenate([r['x' if name=='movement' else 'prior_x'] for _,r in group]))
            logits = np.mean([net(x).numpy() for net in trained(path.parent.parent,banks,s,name)], axis=0)
            decisions.append(np.split(logits>0, ends))
        for ((g,a,q,t,_,d,w),r), geom, material, motion in zip(group,*decisions,strict=True):
            old, allow = r['frozen_join'], r['frozen_prior']
            arms = (old & allow, old & material, motion & allow, motion & geom, motion & material)
            # Count errors separately from recovering the full partition at this single endpoint.
            physical_count = len(set(r['tr']))
            # Encode the monitored intervention by the three adjacent physical relations.
            membership = tuple(r['tr'][:-1] == r['tr'][1:])
            conditions = worlds.setdefault((g,a,s,q,t,d),{})
            decisions = np.zeros((len(arms),3),int)
            assert membership not in conditions
            conditions[membership] = decisions
            for j,v in enumerate(arms):
                exact = correct(r,v)
                flags[g,a,s,q,j] &= exact
                count = components(r['n'],r['pair'][v])[0]
                decisions[j] = (count,count==physical_count,exact)
                event = 0 if exact else 1 if count==physical_count else 2 if count<physical_count else 3
                tally[g,a,s,q,j,event] += 1
    for (g,a,s,q,t,d),cases in worlds.items():
        assert len(cases)==8
        for bits, separate in cases.items():
            for i, joined in enumerate(bits):
                if joined:
                    continue
                key = (*bits[:i],True,*bits[i+1:])
                together = cases[key]
                block = counterfactuals[g,a,s,q]
                block[:,0] += 1
                block[:,1] += separate[:,0]-together[:,0] == 1
                block[:,2] += separate[:,1]*together[:,1]
                block[:,3] += separate[:,2]*together[:,2]
    with np.load(path.with_suffix('.summary.npz')) as prev:
        np.testing.assert_array_equal(flags[...,0],prev['flags'][...,0])
    return flags, tally, counterfactuals


def crossbank(root):
    verdict = True
    result = {}
    for panel, other in ((612,614),(614,612)):
        paths = sorted((root/str(panel)).glob('*.pkl.gz'))
        with ProcessPoolExecutor(8) as pool:
            futures = [pool.submit(evaluate,path,(other,)) for path in paths]
            flags, tally, paired = map(np.stack,zip(*(f.result() for f in futures)))
        np.savez_compressed(root/f'transfer-{panel}.npz', flags=flags, tally=tally, paired=paired, ids=[p.name.split('.')[0] for p in paths])
        scores = flags.sum(0)
        gains = scores[1,0,:,1,4,None] - scores[1,0,:,1,:4]
        ok = ((scores[...,4] >= .75*len(paths)).all() and (gains[:,1:3] >= 4).all()
              and (gains[:,3] >= 2).all() and (scores[0,...,4]-scores[0,...,0] >= -2).all())
        result[panel] = dict(attempted=64, verified=len(paths), trained_on=other, complete=scores.tolist(),
                             folded_gains=gains.tolist(), query_outcomes=tally.sum(0).tolist(), paired=paired.sum(0).tolist(), qualifies=bool(ok))
        verdict &= bool(ok)
    (root/'training.json').write_text(json.dumps(dict(qualifies=verdict, banks=result,
           paired_outcomes=['comparisons','signed_count_change_correct','both_counts_correct','both_memberships_correct'],
           outcomes=['exact','count_only','undercount','overcount'],
           arms=['frozen','new_material_only','new_movement_only','new_geometry_movement','new_material_movement']),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--prepare',action='store_true')
    args=p.parse_args()
    (prepare if args.prepare else crossbank)(args.root)
