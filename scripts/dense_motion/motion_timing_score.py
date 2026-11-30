"""Measure complete grouping under a paired change to the within-clip motion profile."""
import argparse
import json
from pathlib import Path
import numpy as np
from dense_motion.direction_practice_score import read,predictions,physical_queries,draws,describe

def score(root,panel=473):
    rd=draws(4,16,panel*1000+817)
    stats,changes,gates,archive={},{},{},{}
    for s in (0,1):
        b=read(root/'bank',s)
        ids=b['ids']
        assert len(set(ids))==len(ids)==64 and (ids//1000000==panel).all()
        np.testing.assert_array_equal(archive.setdefault('ids',ids),ids)
        pred=dict(predictions(root.parent/'direction-balanced-practice',b,s,False))
        pred['removal']=b['y']==0
        for arm,val in pred.items():
            hits,_=physical_queries(b,val,settings=6)
            for d in (0,1):
                for q in (0,1):
                    pieces=[]
                    for g in range(3):
                        h=hits[:,q,3*d+g]
                        v=h.all((1,2))
                        k=f'{s}_{arm}_{d}_{q}_{g}';archive[k]=v
                        stats[k]=dict(complete=describe(v,rd),direct=describe(h.mean((1,2)),rd))
                        pieces.append(v)
                    k=f'{s}_{arm}_{d}_{q}'
                    x=archive[k]=np.mean(pieces,axis=0)
                    stats[k]=describe(x,rd)
                    if q:
                        delta=x-archive[f'{s}_{arm}_{d}_0']
                        changes[f'{s}_{arm}_{d}']=describe(delta if panel==473 else -delta,rd)
            if panel==475:
                gates[f'{s}_{arm}']={f'chain_advantage_{d}':bool(changes[f'{s}_{arm}_{d}'][0]>=.10 and changes[f'{s}_{arm}_{d}'][1]>0) for d in (0,1)}
                continue
            gates[f'{s}_{arm}']=bool(min(changes[f'{s}_{arm}_{d}'][0] for d in (0,1))>=-.05 and min(stats[f'{s}_{arm}_{d}_{q}'][0] for d in (0,1) for q in (0,1))>=.75)
    np.savez_compressed(root/'layouts.npz',**archive)
    (root/'final.json').write_text(json.dumps(dict(systems=stats,effects=changes,gates=gates),indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path)
    p.add_argument('--panel',type=int,choices=(473,475),default=473)
    a=p.parse_args();score(a.root,a.panel)
