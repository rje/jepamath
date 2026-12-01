"""Audit all untrained, unambiguous worked triples in a finite numeric range."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from dense_motion.quantity_sign_exam import load_heads,winners
from dense_motion.quantity_sign_source import OPS,outcome
from dense_motion.quantity_three_signs import DEMOS


def cases(home):
    with np.load(home/'quantity-sign-selector/upload/episodes.npz') as z:
        seen=set(map(tuple,z['x0']))|set(map(tuple,z['x1']))
    held={(a,b,outcome(op,a,b)) for op,a,b in DEMOS}
    rows=[]
    for a in range(1,10):
        for b in range(1,6):
            results=[outcome(op,a,b) for op in OPS]
            for m,y in enumerate(results):
                triple=(a,b,y)
                if 1<=y<=10 and results.count(y)==1 and triple not in seen and triple not in held:rows.append((triple,m))
    return rows


@torch.inference_mode()
def run(home):
    root=home/'quantity-sign-selector';rows=cases(home);x=np.array([r[0] for r in rows]);m=np.array([r[1] for r in rows])
    scores=[];choices=[]
    for seed in (0,1):
        net,_=load_heads(root,seed)
        sel=winners(net(torch.tensor(x,dtype=torch.float32)/5).numpy());choices.append(sel.tolist())
        acc=sel[np.arange(len(x)),m]
        scores.append(dict(overall=float(acc.mean()),by_operation=[float(acc[m==i].mean()) for i in range(3)]))
    result=dict(mode='numeric diagnostic',operations=OPS,counts=np.bincount(m).tolist(),triples=x.tolist(),expected=m.tolist(),
                scores=scores,choices=choices)
    (root/'numeric-range.json').write_text(json.dumps(result,indent=2)+'\n')
    print('unseen numeric cases',np.bincount(m),scores)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path);run(p.parse_args().home.resolve())
