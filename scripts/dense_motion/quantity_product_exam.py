"""Predict an unseen physical product with only the separately taught factor cards."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from dense_motion.quantity_product_fit import network
from dense_motion.quantity_product_source import PAIRS

METHODS=('observed','shuffled','addition','double left','double right','double larger',
         'nearest source','fixed right','fixed left','exact factors','supplied multiplication')
QUERIES=[(3,3),(3,2),(2,3),*PAIRS]


@torch.inference_mode()
def evaluate(home,bank):
    root=home/'quantity-product-head'
    folder=home/f'quantity-product-{bank}'
    if not (folder/'source.npz').exists():return False
    with np.load(folder/'source.npz') as z:ids,values=z['ids'],z['decks']
    cells=ids%1000000//10000
    rng=np.random.default_rng(bank)
    order=np.array([rng.permutation(10) for _ in ids])
    codes=np.take_along_axis(values,order[:,None,:],axis=2)
    names=np.argsort(order,axis=1)
    q=np.array(QUERIES)
    answers=q.prod(1)
    whole=[];individual=[];raw=[]
    for seed in (0,1):
        def predictor(arm):
            state=torch.load(root/'results'/f'{seed}-{arm}.pt',map_location='cpu',weights_only=True)
            net=network().eval();net.load_state_dict(state['weights'])
            def run(x):
                x=torch.tensor(x,dtype=torch.float32)
                return (net((x-state['xm'])/state['xs']).squeeze(-1)*state['ys']+state['ym']).numpy()
            return run
        observed,shuffled=predictor('observed'),predictor('shuffled')
        with np.load(root/'upload/lessons.npz') as z:sx,sy=z[f'x{seed}'],z[f'y{seed}']
        unique=np.unique(sx,axis=0)
        uy=np.array([np.mean(sy[(sx==x).all(1)]) for x in unique])
        raw.append(dict(seed=seed,queries=QUERIES,exact_input_prediction=observed(q).tolist()))
        trial=[];singles=[]
        for i in range(len(ids)):
            jk=np.array([(j,k) for j in range(len(ids)) for k in range(len(ids)) if len({cells[i],cells[j],cells[k]})==3])
            j,k=jk.T
            a=codes[j[:,None],seed,names[j[:,None],q[:,0]-1]]
            b=codes[k[:,None],seed,names[k[:,None],q[:,1]-1]]
            x=np.stack((a,b),-1)
            dist=((x[:,:,None]-unique)**2).sum(-1)
            nearest=dist==dist.min(-1,keepdims=True)
            predictions=(observed(x),shuffled(x),a+b,2*a,2*b,2*np.maximum(a,b),
                         (nearest*uy).sum(-1)/nearest.sum(-1),observed(np.stack((a,np.full_like(b,2)),-1)),
                         observed(np.stack((np.full_like(a,2),b),-1)),np.broadcast_to(observed(q),a.shape),a*b)
            opts=order[i]>=1
            deck=codes[i,seed,opts];labels=order[i,opts]+1
            dist=np.abs(np.stack(predictions,axis=-1)[...,None]-deck)
            best=dist==dist.min(-1,keepdims=True)
            credit=(best*(labels==answers[:,None])[None,:,None,:]).sum(-1)/best.sum(-1)
            credit*=((a>0)&(b>0))[:,:,None] & bool(np.all(deck>0))
            trial.append(credit[:,:3].prod(1).mean(0));singles.append(credit.mean(0))
        whole.append(trial);individual.append(singles)
    whole=np.array(whole);singles=np.array(individual);mean=whole.mean(1);per=whole.reshape(2,4,6,-1).mean(2)
    passed=bool(mean[:,0].min()>=.75 and per[:,[1,3],0].min()>=.75 and (mean[:,0]-mean[:,1:9].max(1)).min()>=.25)
    result=dict(qualified=passed,layouts=ids.tolist(),methods=METHODS,queries=QUERIES,joint=mean.tolist(),
                joint_by_palette=per.tolist(),per_query=singles.mean(1).tolist(),diagnostic=raw)
    np.savez_compressed(folder/'layout-scores.npz',layouts=ids,joint=whole,per_query=singles)
    (folder/'exam.json').write_text(json.dumps(result,indent=2)+'\n')
    print(bank,passed,'joint',mean[:,0],'individual',singles.mean(1)[:,:3,0],'exact-card outputs',[r['exact_input_prediction'][:3] for r in raw],flush=True)
    return passed


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path);p.add_argument('bank',type=int,choices=[834,836])
    a=p.parse_args();evaluate(a.home.resolve(),a.bank)
