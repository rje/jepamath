"""Decompose conditional-operation failures using frozen exact inputs and reversible unions."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from dense_motion.quantity_worked_exam import EXAMPLES,QUERIES,setup
from dense_motion.quantity_worked_fit import network


@torch.inference_mode()
def run(home):
    torch.set_num_threads(1)
    root=home/'quantity-worked-operation'
    gate=json.loads((root/'development/decision.json').read_text())
    if gate['qualified']:
        return
    trips,(demo,left,right,options)=setup(home,766)
    with np.load(home/'quantity-binary-addition/results/binary.npz') as z:w=z['weights'][:,0]
    rows=[]
    for seed in range(2):
        z=torch.load(root/'results'/f'{seed}-0.pt',weights_only=True,map_location='cpu')
        net=network().eval();net.load_state_dict(z['net'])
        for x,y in QUERIES:
            for n,examples in enumerate(EXAMPLES):
                for meaning,ex in enumerate(examples):
                    target=x+y if meaning==0 else x-y
                    exact=torch.tensor([[*ex,x,y]],dtype=torch.float32)
                    pred=net((exact-z['mean'])/z['std']).item()*z['std']+z['mean']
                    answers=np.arange(2,9)
                    dist=abs(answers-pred);win=dist==dist.min()
                    a,b,o=(demo[:,k-2,seed] for k in ex)
                    l,r,c=w[seed]
                    forward=abs(l*a+r*b+c-o)
                    reverse=abs(l*o+r*b+c-a)
                    same=forward==reverse
                    use_reverse=reverse<forward
                    q=left[:,x-2,seed,None];s=right[:,y-2,seed,None];cands=options[:,:,seed]
                    f=abs(l*q+r*s+c-cands)
                    u=abs(l*cands+r*s+c-q)
                    def credit(d):
                        winners=d==d.min(axis=1,keepdims=True)
                        return winners[:,target-2]/winners.sum(axis=1)
                    cf,cu=credit(f),credit(u)
                    score=np.where(same,(cf+cu)/2,np.where(use_reverse,cu,cf))
                    rows.append(dict(seed=seed,x=x,y=y,example_pair=n,meaning=meaning,target=target,
                        exact_prediction=pred,exact_network_credit=float(win[target-2]/win.sum()),
                        physical_relation_credit=float(score.mean()),
                        physical_direction_credit=float(np.where(same,.5,use_reverse==bool(meaning)).mean())))
    (root/'development/trace.json').write_text(json.dumps(rows,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path)
    run(p.parse_args().home.resolve())
