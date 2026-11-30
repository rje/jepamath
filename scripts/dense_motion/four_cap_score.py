"""Layout-level count and controlled one-join effects for the chain-length transfer."""
import argparse,json
from itertools import product
from pathlib import Path
import numpy as np
from dense_motion.common_motion_score import draws,describe


def score(root):
    banks=[np.load(root/f'cell-{c}.npz') for c in range(4)]
    ids=np.concatenate([d['ids'] for d in banks]);assert len(set(ids))==64 and (ids//1000000==434).all()
    stats={};gates={};records={'ids':ids};rd=draws(4,16,434728)
    for key in banks[0].files:
        if key=='ids':continue
        s,q,t,ns,arm=key.split('_');n=int(ns)
        words=np.array(list(product((0,1),repeat=n-1)));truth=1+words.sum(1)
        pred=records[key]=np.concatenate([d[key] for d in banks]);hit=pred==truth
        units=[]
        for low,bits in enumerate(words):
            for j in np.flatnonzero(bits==0):
                high=low+(1<<(n-2-int(j)))
                units.append(dict(source=low,join=int(j),destination=high,accuracy=describe(pred[:,high]-pred[:,low]==1,rd)))
        # For four caps lock the outside join (left/right balanced by layout)
        # to closed, giving four matched assignments with physical totals 1,2,2,3.
        subset=(np.stack([hit[i,words[:,0 if i%2 else -1]==0] for i in range(len(hit))]) if n==4 else hit)
        o=stats[key]=dict(joint=describe(hit.all(1),rd),direct=describe(hit.mean(1),rd),units=units,
                         subset_joint=describe(subset.all(1),rd),full_count=describe(hit[:,-1],rd),
                         by_count=[describe(hit[:,truth==v].mean(1),rd) for v in range(1,n+1)],
                         best_constant=float(np.bincount(truth).max()/len(truth)))
        gates[key]=bool(o['joint'][0]>=.75 and o['direct'][0]>=.85 and all(u['accuracy'][0]>=.75 for u in units))
    (root/'summary.json').write_text(json.dumps(dict(systems=stats,gates=gates),indent=2)+'\n')
    np.savez_compressed(root/'layouts.npz',**records)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);score(p.parse_args().root)
