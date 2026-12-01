"""Decompose remaining grouping errors by count and native-graph feasibility."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
import pickle
import numpy as np
from dense_motion.group_consistency import correct
from dense_motion.passive_proposal_ceiling import outcome
from dense_motion.two_weak_probes import components

LABELS=('right','too_few','too_many','wrong_members_only')
CAUSES=('impossible','representable_missing_track','representable_tracked')


def scene(path):
    with gzip.open(path,'rb') as f:rows=pickle.load(f)
    counts=np.zeros((2,2,2,4,4),int);failures=np.zeros((2,2,2,4,3),int)
    for (a,q,t,s,d,w),row in rows.items():
        edge=row['logits'][1]>0
        k=len(set(row['tr']));num=components(row['n'],row['pair'][edge])[0]
        right=correct(row,edge)
        status=0 if right else (1 if num<k else (2 if num>k else 3))
        counts[a,s,q,k-1,status]+=1
        if not right:
            can=outcome(row)=='possible'
            tracked=len(edge)>0 and (row['x'][:,-1]==1).all()
            failures[a,s,q,k-1,int(can)*(1+int(tracked))]+=1
    assert np.array_equal(counts[...,1:].sum(-1),failures.sum(-1))
    return counts,failures


def study(root,p):
    files=sorted((root/str(p)).glob('*.pkl.gz'));assert len(files)==96
    with ProcessPoolExecutor(8) as pool:
        vals=list(pool.map(scene,files))
    counts,failures=map(np.stack,zip(*vals))
    done=~failures.any(axis=(-1,-2));can=~failures[...,0].any(-1)
    with np.load(root/f'{p}-layouts.npz') as z:
        np.testing.assert_array_equal(done,z['flags'][...,1,:].all(-1))
    out=dict(verified=len(vals),errors=LABELS,causes=CAUSES,queries=counts.sum(0).tolist(),
             failure_queries=failures.sum(0).tolist(),affected_layouts=(counts.sum(-2)>0).sum(0).tolist(),
             layouts_by_cause=(failures.sum(-2)>0).sum(0).tolist(),
             complete=done.sum(0).tolist(),ceiling=can.sum(0).tolist())
    (root/f'errors-{p}.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('root',type=Path);args=parser.parse_args()
    for p in (509,511):study(args.root,p)
