"""Keep physical truth and paint-independent proposals explicit in the connector visibility test."""
import argparse
from pathlib import Path
from itertools import product
import json
import numpy as np
from dense_motion.temporal_connection_score import decisions,read,physical_queries,world_counts,TRUTH,draws,describe


def score(root):
    source=root.parent/'temporal-connection';rd=draws(4,16,466771)
    stats={};effects={};archive={}
    for s in (0,1):
        b=read(root/'bank',s);ids=b['ids'];assert len(set(ids))==64 and np.all(ids//1000000==466)
        np.testing.assert_array_equal(ids,archive.setdefault('ids',ids))
        out=decisions(source,b,s,True)
        out['motion']=b['motion']<.5;out['path']=out['motion']&b['path']
        for a,v in out.items():
            exact,_=physical_queries(b,v,settings=4);p=world_counts(b,v,{(q,g):8 for q,g in product((0,1),range(4))})
            for t in (0,1):
                if a in ('motion','removal'):
                    for k in (0,2):np.testing.assert_array_equal(exact[:,t,k],exact[:,t,k+1])
                for g in range(4):
                    key=f'{s}_{t}_{g}_{a}';j=exact[:,t,g].all((1,2))
                    archive[key]=j;stats[key]=dict(complete=describe(j,rd),direct=describe(exact[:,t,g].mean((1,2)),rd),counts=describe((p[t,g]==TRUTH).mean(1),rd))
                for i,j in ((3,0),(1,0),(2,0),(3,1),(3,2)):
                    diff=archive[f'{s}_{t}_{i}_{a}'].astype(float)-archive[f'{s}_{t}_{j}_{a}']
                    effects[f'{s}_{t}_{a}_{i}_vs_{j}']=describe(diff,rd)
    f=[np.load(root/'bank'/f'signal-{c}.npz') for c in range(4)]
    np.testing.assert_array_equal(np.concatenate([d['ids'] for d in f]),archive['ids'])
    signal=np.concatenate([d['signal'] for d in f]);gray=np.concatenate([d['gray'] for d in f])
    for t,g,i in product((0,1),(0,1),(0,1)):
        stats[f'signal_{t}_{g}_{i}']=describe(signal[:,t,g,i],rd)
    for t,i in product((0,1),repeat=2):effects[f'signal_{t}_{i}']=describe(signal[:,t,1,i]-signal[:,t,0,i],rd)
    archive.update(signal=signal,gray=gray)
    (root/'final.json').write_text(json.dumps(dict(systems=stats,effects=effects),indent=2)+'\n')
    np.savez_compressed(root/'layouts.npz',**archive)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();score(a.root)
