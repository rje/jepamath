"""Attribute exact-program execution misses on the registered three-step domain."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
import torch
from dense_motion.quantity_deep_rules import PROGRAMS, PAIRS
from dense_motion.quantity_three_signs import frozen_operations


@torch.inference_mode()
def run(home):
    root=home/'quantity-deep-rules'
    spec=json.loads((root/'design.json').read_text())
    with np.load(home/'quantity-sign-910/material.npz') as z:decks=z['decks']
    if not np.all(decks==np.arange(1,11)):
        raise ValueError('This compact trace requires all photographed calibration and operand readings to agree.')
    output=[]
    for s in (0,1):
        calc=frozen_operations(home,s)
        x,y=np.array([(a,b) for a in range(1,11) for b in range(1,11)]).T
        raw=calc(np.repeat(decks[:1,s],len(x),0),x,y).reshape(10,10,3)
        def execute(p,a,b,replace,swap):
            v=a;ideal=a;fault=None
            steps=[(p[0],b),*((k//2,(a,b)[k%2]) for k in p[1:])]
            for index,(op,operand) in enumerate(steps):
                desired=(ideal+operand,ideal-operand,ideal*operand)[op]
                if v is not None:
                    left,right=v,operand
                    if swap and op==2 and left>right:left,right=right,left
                    value=(left+right,left-right,left*right)[op] if op in replace else raw[left-1,right-1,op]
                    if np.isfinite(value) and .5<=value<=10.5:
                        near=abs(np.arange(1,11)-value)
                        candidates=np.flatnonzero(near==min(near))+1
                        v=int(candidates[0]) if len(candidates)==1 else None
                    else:v=None
                    if fault is None and v!=desired:
                        fault=(index,op,int(left),int(right),int(desired),None if not np.isfinite(value) else round(float(value),4))
                ideal=desired
            return v==ideal,fault
        rows=[];faults=Counter()
        for replace,swap in [((),False),((0,),False),((1,),False),((2,),False),((1,2),False),((),True)]:
            whole=[]
            for rule in spec['selected']:
                hits=[]
                for ix in rule['query']:
                    ok,first=execute(PROGRAMS[rule['target']],*PAIRS[ix],replace,swap)
                    hits.append(ok)
                    if not replace and not swap and not ok and first:faults[first]+=1
                whole.append(all(hits))
            rows.append(dict(exact_ops=replace,smaller_factor_first=swap,complete=sum(whole),total=len(whole)))
        output.append(dict(seed=s,conditions=rows,first_errors=[dict(stage=idx+1,operation=op,left=l,right=r,expected=want,
            observed=pred,queries=n) for (idx,op,l,r,want,pred),n in faults.most_common()]))
    (root/'trace.json').write_text(json.dumps(output,indent=2))
    for row in output:print(row['seed'],[v['complete'] for v in row['conditions']],row['first_errors'][:2])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path);run(p.parse_args().home.resolve())
