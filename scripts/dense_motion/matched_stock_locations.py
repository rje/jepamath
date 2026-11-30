"""Test whether counts are invariant when every piece translates between covered sites."""
import argparse,json
from itertools import product
from pathlib import Path
import numpy as np
from dense_motion.covered_transfer import ARMS,score,draws,describe


def evaluate(root):
    out={}
    for arm in ARMS:
        score(root/arm,433,root.parent)
        memory=json.loads((root/arm/'summary.json').read_text());out[arm]={'memory':sum(memory['gates'].values()),'data':{}}
        counts=np.concatenate([np.load(root/arm/f'cell-{c}.npz')['counts'] for c in range(4)]).reshape(64,2,2,4)
        for q,s in product(range(2),repeat=2):
            selected=np.arange(q,64,2)
            ranks=selected%16;touch=(ranks//4)%2==(ranks//2)%2
            for key,inc in [('all',np.ones(32,bool)),('touching',touch),('tabs',~touch)]:
                vals=counts[selected[inc],s]
                rd=draws(4,len(vals)//4,433009)
                hit=vals==[1,2,2,3]
                v={k:describe(x,rd) for k,x in dict(both=hit.all(1).mean(1),
                    mismatch=(vals[:,0]!=vals[:,1]).mean(1),site_difference=(hit[:,0].astype(float)-hit[:,1]).mean(1),
                    site0=hit[:,0].mean(1),site1=hit[:,1].mean(1)).items()}
                v['passes']=bool(v['both'][0]>=.9 and v['mismatch'][0]<=.05 and abs(v['site_difference'][0])<=.05)
                out[arm]['data'][f'{q}_{s}_{key}']=v
    (root/'summary.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);evaluate(p.parse_args().root)
