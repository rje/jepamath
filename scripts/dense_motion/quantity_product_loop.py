"""Bound the effect of a supplied stopping rule on the previously learned addition."""
import argparse
import json
from itertools import product
from pathlib import Path
import numpy as np

from dense_motion.quantity_product_transfer import addition, repeat


def run(home):
    src=home/'quantity-product-840'
    baseline=json.loads((src/'decision.json').read_text())
    if baseline['all_qualified'] or not baseline['reference_qualified']:return
    with np.load(src/'scores.npz') as z:ids,lib,labels,splits=[z[k] for k in ('ids','library','labels','splits')]
    with np.load(home/'quantity-binary-addition/results/binary.npz') as z:weights=z['weights']
    cells=ids%1000000//10000
    query=np.array(list(product((3,4,5),repeat=2)))
    scores=[]
    for seed in (0,1):
        w,shuffled=weights[seed];rows=[]
        for i in range(len(ids)):
            parts=lib[i,seed,np.arange(1,4),splits[i]-1]
            deck=addition(w,addition(w,parts[:,0],parts[:,1]),parts[:,2])
            j,k=np.where((cells[:,None]!=cells[None,:])&(cells[:,None]!=cells[i])&(cells[None,:]!=cells[i]))
            a,b=lib[j[:,None],seed,0,query[:,0]-1],lib[k[:,None],seed,0,query[:,1]-1]
            y=np.stack([repeat(ww,a,b,once) for ww,once in ((w,False),(w,True),(shuffled,False))],axis=-1)
            dist=abs(y[...,None]-deck);best=dist==dist.min(-1,keepdims=True)
            hits=(best*(labels[i]==query.prod(1)[:,None])[None,:,None]).sum(-1)/best.sum(-1)
            rows.append((hits*((a>0)&(b>0)&np.all(parts>0))[:,:,None]).mean(0))
        scores.append(rows)
    h=np.array(scores);v=h.mean(1);p=h.reshape(2,4,6,9,3).mean(2)
    ok=bool(v[:,:,0].min()>=.75 and p[:,[1,3],:,0].min()>=.75 and (v[:,:,0]-v[:,:,1:].max(-1)).min()>=.25)
    result=dict(qualified=ok,scores=v.tolist(),by_palette=p.tolist(),questions=query.tolist(),methods=['supplied loop, learned add','single addition','supplied loop, shuffled add'])
    (src/'supplied-loop.json').write_text(json.dumps(result,indent=2)+'\n')
    print(ok,v[:,:,0])


if __name__=='__main__':
    arg=argparse.ArgumentParser();arg.add_argument('home',type=Path);run(arg.parse_args().home.resolve())
