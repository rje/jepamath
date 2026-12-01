"""Retain the original complete numerical audit for every selector comparison."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from dense_motion.quantity_sign_compare import ARMS,logits
from dense_motion.quantity_sign_coverage import cases
from dense_motion.quantity_sign_exam import compare_heads,winners
from dense_motion.quantity_three_signs import frozen_operations


@torch.inference_mode()
def run(home):
    rows=cases(home);x=np.array([r[0] for r in rows]);m=np.array([r[1] for r in rows])
    tbl=np.tile(np.arange(1,11),(len(x),1))
    scores={};root=home/'quantity-sign-compare'
    for arm in ARMS:
        stats=[]
        for s in (0,1):
            net,_=compare_heads(root,s,arm);p=frozen_operations(home,s)(tbl,x[:,0],x[:,1])
            choices=winners(logits(net,arm,torch.tensor(x,dtype=torch.float32),torch.tensor(p,dtype=torch.float32)).numpy())
            acc=choices[np.arange(len(x)),m];stats.append(dict(overall=float(acc.mean()),by_operation=[float(acc[m==i].mean()) for i in range(3)],credit=acc.tolist(),chosen=choices.argmax(1).tolist()))
        scores[arm]=stats
    result=dict(counts=np.bincount(m).tolist(),triples=x.tolist(),expected=m.tolist(),scores=scores)
    (root/'numeric-range.json').write_text(json.dumps(result,indent=2)+'\n')
    print({a:[round(v['overall'],3) for v in vals] for a,vals in scores.items()})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path);run(p.parse_args().home.resolve())
