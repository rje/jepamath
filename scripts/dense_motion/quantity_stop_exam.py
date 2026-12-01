"""Score learned stopping on held products and group requests beyond the teaching range."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product as pairs
import json
from pathlib import Path

import numpy as np
import torch

from dense_motion.quantity_product_decks import layout
from dense_motion.quantity_product_transfer import addition, product, repeat
from dense_motion.quantity_stop_fit import network

QUESTIONS=list(pairs((3,4,5),repeat=2))+[(6,2),(7,2),(8,2),(9,2),(6,3),(7,3),(8,3)]
METHODS=['learned stop','shuffled stop','one addition','direct product','supplied repetition','addition','double larger']


def stopping_table(root,seed,arm):
    net=network().eval()
    net.load_state_dict(torch.load(root/'results'/f'{seed}-{arm}.pt',weights_only=True,map_location='cpu'))
    requested,progress=np.meshgrid(np.arange(11),np.arange(1,11),indexing='ij')
    inp=torch.tensor(np.stack((requested,progress),axis=-1),dtype=torch.float32)/5
    logits=net(inp).squeeze(-1).detach().numpy()
    stop=logits>=0
    first=np.where(stop.any(1),stop.argmax(1)+1,0)
    return first,logits


def run(home,bank):
    root=home/'quantity-product-stops'
    if not (root/'results/fit.json').exists():return False
    if bank==846 and not json.loads((home/'quantity-product-844/decision.json').read_text())['qualified']:return False
    dest=home/f'quantity-product-{bank}';dest.mkdir(exist_ok=True)
    with ProcessPoolExecutor(4) as pool:rows=list(pool.map(layout,[(home,c,k,bank) for c in range(4) for k in range(6)]))
    ids,lib,labels,splits=map(np.array,zip(*rows));cells=ids%1000000//10000
    with np.load(home/'quantity-binary-addition/results/binary.npz') as z:weights=z['weights']
    q=np.array(QUESTIONS);targets=q.prod(1)
    scores=[];diagnostics=[]
    with torch.inference_mode():
        for seed in (0,1):
            w=weights[seed,0];direct=product(home/'quantity-product-head',seed,'observed')
            observed,logits=stopping_table(root,seed,'observed');shuffled,_=stopping_table(root,seed,'shuffled')
            trace=repeat(w,observed[q[:,0]],q[:,1],False)
            diagnostics.append(dict(requested=list(range(1,11)),stopped_at=observed[1:].tolist(),shuffled_stopped_at=shuffled[1:].tolist(),
                        exact_input_unrounded=[float(y) if observed[a] else None for y,(a,_) in zip(trace,q)],decision_logits=logits[1:].tolist()))
            hits=[]
            for i in range(len(ids)):
                parts=lib[i,seed,np.arange(1,4),splits[i]-1]
                deck=addition(w,addition(w,parts[:,0],parts[:,1]),parts[:,2])
                j,k=np.where((cells[:,None]!=cells[None,:])&(cells[:,None]!=cells[i])&(cells[None,:]!=cells[i]))
                a,b=lib[j[:,None],seed,0,q[:,0]-1],lib[k[:,None],seed,0,q[:,1]-1]
                oa=observed[np.maximum(a,0)];sa=shuffled[np.maximum(a,0)]
                ys=np.stack((repeat(w,oa,b,False),repeat(w,sa,b,False),repeat(w,a,b,True),direct(a,b),
                             repeat(w,a,b,False),a+b,2*np.maximum(a,b)),-1)
                dist=abs(ys[...,None]-deck)
                best=dist==dist.min(-1,keepdims=True)
                credit=(best*(labels[i]==targets[:,None])[None,:,None]).sum(-1)/best.sum(-1)
                credit*=((a>0)&(b>0)&np.all(parts>0))[:,:,None]
                credit[:,:,0]*=oa>0;credit[:,:,1]*=sa>0
                hits.append(credit.mean(0))
            scores.append(hits)
    h=np.array(scores);v=h.mean(1);per=h.reshape(2,4,6,len(q),len(METHODS)).mean(2)
    # The original direct operator is a comparator with eight prior successes.
    controls=v[:,:,[1,2,5,6]].max(-1)
    absolute=(v[:,:,0].min(0)>=.75)&(per[:,[1,3],:,0].min((0,1))>=.75)
    ref=(v[:,:,4].min(0)>=.75)&(per[:,[1,3],:,4].min((0,1))>=.75)
    qualified=absolute & ref & ((v[:,:,0]-controls).min(0)>=.25)
    result=dict(qualified=bool(qualified[:9].all()),qualified_by_fact=qualified.tolist(),accuracy_floor_by_fact=absolute.tolist(),
          questions=QUESTIONS,methods=METHODS,scores=v.tolist(),by_palette=per.tolist(),diagnostics=diagnostics,layouts=ids.tolist())
    np.savez_compressed(dest/'scores.npz',ids=ids,library=lib,labels=labels,splits=splits,hits=h)
    (dest/'decision.json').write_text(json.dumps(result,indent=2)+'\n')
    print(bank,result['qualified'],'raw',v[:,:,0], 'qualified',qualified,flush=True)
    return result['qualified']


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path);p.add_argument('bank',type=int,choices=(844,846))
    a=p.parse_args();run(a.home.resolve(),a.bank)
