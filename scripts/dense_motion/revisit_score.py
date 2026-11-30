"""Evaluate optimized first/latest gates on matched unchanged and revised stock histories."""
from itertools import permutations
from pathlib import Path
import argparse
import json
import numpy as np
import torch
from dense_motion.glimpse_fit import read_inputs
from dense_motion.glimpse_score import metrics
from dense_motion.glimpse_update import schedule
from dense_motion.revisit_fit import features, predict
from dense_motion.three_covers import ASSIGN,histories,remember
from learned_contributions.evaluate import draws
from motion_grouping.analyze import describe


@torch.inference_mode()
def run(root):
    weights=np.load(root/'results/weights.npz')
    stable=[(tuple(2*j+n-1 for j,n in zip(loc,vals,strict=True)),assign) for vals,loc,_,assign in histories()]
    changes=[q for pair in schedule() for q in pair]
    systems={}
    difference={}
    gates={}
    rd=draws(4,16,389963)
    for s in (0,1):
        inp,teacher,ids=read_inputs(root/'transfer',s)
        assert len(set(ids))==64 and np.all((ids>=389000000)&(ids<390000000))
        paired={}
        for task,rows in [('stable',stable),('changes',changes)]:
            truth=np.array([sum(a) for _,a in rows]).reshape(1,1,-1,2)
            assert np.all(truth==[4,5])
            idx=np.array([i for i,_ in rows])
            xx=inp[:,idx]
            n=len(rows)//2
            direct=teacher[:,[ASSIGN.index(a) for _,a in rows]]
            ref=np.array([[remember(v[:,0],v[:,1:]*32)[0] for v in row] for row in xx])
            for key,v in [('future',direct),('lookup',ref)]:
                systems[f'{s}_{task}_{key}']=metrics(v.reshape(64,1,n,2),truth,rd)
            predictions={}
            for perm in (permutations(range(4)) if task=='stable' else [tuple(range(4))]):
                a=xx.copy()
                a[...,1:]=xx[:,:,perm,1:]
                feat=torch.from_numpy(features(a.reshape(-1,4,3)))
                for arm,method in [('first','first'),('stationary','learn'),('supplement','learn'),('supplement','first'),('supplement','last')]:
                    p=torch.from_numpy(weights[f'{s}_{arm}'])
                    name=arm if (arm=='first' or method=='learn') else arm+'-'+method
                    predictions.setdefault(name,[]).append(predict(p,feat,method).numpy().reshape(64,n,2))
            for arm,values in predictions.items():
                q=np.stack(values,axis=1)
                out=systems[f'{s}_{task}_{arm}']=metrics(q[:,:1],truth,rd)
                hits=(abs(q-truth)<.5).all(-1).mean(-1)
                paired[task,arm]=hits[:,0]
                if task=='stable':
                    drop=out['shuffle_joint_drop']=describe(hits[:,0]-hits.mean(1),rd)
                    gates[f'{s}_stable_{arm}']=bool(out['direct'][0]>=.85 and out['joint'][0]>=.75 and out['contrast'][0]>=.75 and drop[0]>=.15)
            difference[f'{s}_{task}']=describe(paired[task,'supplement']-paired[task,'stationary'],rd)
        d=difference[f'{s}_changes']
        gates[f'{s}_change_lesson']=bool(d[0]>=.2 and d[1]>0 and difference[f'{s}_stable'][1]>-.05)
    (root/'summary.json').write_text(json.dumps(dict(systems=systems,differences=difference,gates=gates),indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    run(p.parse_args().root)
