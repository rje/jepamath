"""Compose two frozen conditional updates with no intermediate answer-card selection."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from dense_motion.quantity_worked_exam import setup
from dense_motion.quantity_worked_fit import network

# Each tuple specifies start, inner operation, outer operation, and tree association.
PAIRS=[[(x,1,1,'left'),(x,1,-1,'left')] for x in (2,3,4)]
PAIRS += [[(4,1,1,'left'),(4,-1,1,'left')]]
PAIRS += [[(x,-1,1,'left'),(x,1,-1,'right')] for x in (6,7)]
METHODS=('frozen composition','shuffled association','return intermediate','copy start','copy two','grounded correct intermediate','supplied arithmetic')


def credit(pred,answers,target):
    d=abs(pred[:,None]-answers);win=d==d.min(axis=1,keepdims=True)
    return win[:,target-2]/win.sum(1)


@torch.inference_mode()
def run(home,bank):
    torch.set_num_threads(1)
    exp=home/'quantity-worked-operation'
    parent=json.loads((exp/'independent/decision.json').read_text())
    if not parent['qualified']:return
    root=home/'quantity-two-step-binary';stage=root/('development' if bank==768 else 'independent')
    stage.mkdir(parents=True,exist_ok=True)
    triplets,(demo,left,right,cards)=setup(home,bank)
    hits=np.empty((len(triplets),2,len(PAIRS),2,len(METHODS)))
    inner_hits=np.empty(hits.shape[:4])
    for seed in range(2):
        nets=[]
        for arm in range(2):
            z=torch.load(exp/'results'/f'{seed}-{arm}.pt',weights_only=True,map_location='cpu')
            net=network().eval();net.load_state_dict(z['net']);nets.append((net,z['mean'],z['std']))
        def update(arm,direction,a,b):
            ex=(2,2,4) if direction==1 else (6,2,4)
            values=np.column_stack([demo[:,np.array(ex)-2,seed],a,b])
            net,mean,std=nets[arm]
            return net(torch.tensor((values-mean)/std,dtype=torch.float32)).squeeze(1).numpy()*std+mean
        for p,pair in enumerate(PAIRS):
            for j,(n,first,second,tree) in enumerate(pair):
                x=left[:,n-2,seed];y=right[:,0,seed]
                a,b=(x,y) if tree=='left' else (y,y)
                inter=(n if tree=='left' else 2)+2*first
                target=inter+2*second if tree=='left' else n+inter*second
                def outer(v):return (v,y) if tree=='left' else (x,v)
                h=update(0,first,a,b);sh=update(1,first,a,b)
                u,v=outer(a+first*b)
                preds=(update(0,second,*outer(h)),update(1,second,*outer(sh)),h,x,y,
                       update(0,second,*outer(demo[:,inter-2,seed])),u+second*v)
                for m,pred in enumerate(preds):
                    hits[:,seed,p,j,m]=credit(pred,cards[:,:,seed],target)
                inner_hits[:,seed,p,j]=credit(h,cards[:,:,seed],inter)
    acc=hits.mean(0);joint=hits.prod(axis=3).mean(0);avg=joint.mean(1)
    gain=avg[:,0]-avg[:,1:5].max(1)
    passed=bool((acc[...,0]>=.75).all() and (joint[...,0]>=.65).all() and (gain>=.20).all())
    d=dict(qualified=passed,bank=bank,layouts=24,comparisons=len(triplets),pairs=PAIRS,methods=METHODS,
           axes='seed, contrast, expression, method',accuracy=acc.tolist(),joint=joint.tolist(),
           intermediate=inner_hits.mean(0).tolist(),avg_gain=gain.tolist())
    (stage/'decision.json').write_text(json.dumps(d,indent=2)+'\n')
    np.savez_compressed(stage/'comparisons.npz',decks=triplets,hits=hits.astype('f'))
    print(bank,'composition',passed,'joint',joint[...,0].tolist(),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path);p.add_argument('bank',type=int,choices=[768,770])
    a=p.parse_args();run(a.home.resolve(),a.bank)
