"""Use three separately observed collections to ground the larger answer vocabulary."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product as cartesian
import json
from pathlib import Path

import numpy as np
import torch

from dense_motion.quantity_flat_tiles import PALETTES, movie
from dense_motion.quantity_product_source import observe
from dense_motion.quantity_product_transfer import addition, product


def layout(args):
    home,cell,k,bank=args
    rng=np.random.default_rng([bank,cell,k]);ident=bank*1000000+10000*cell+k
    empty=np.full((128,128,3),PALETTES[cell][0],dtype='u1')
    library=np.full((2,4,10),-1);images={}
    for panel,n0 in np.ndindex(4,10):
        n=n0+1
        try:
            clip=np.array(movie(rng,2,cell,empty,remove_index=0)[1] if n==1 else movie(rng,n,cell,empty))
        except ValueError:continue
        library[:,panel,n0]=[observe(home,clip,empty,s) for s in (0,1)]
        if k==0:images[panel,n]=clip[2]
    choices=list(cartesian(range(1,11),repeat=3))
    splits=[rng.choice([q for q in choices if sum(q)==v]) for v in range(8,27)]
    labels=rng.permutation(np.arange(8,27));splits=np.array(splits)[labels-8]
    if k==0:
        samples={f'answer{v}':np.stack([images[i+1,n] for i,n in enumerate(split)]) for v,split in zip(labels,splits) if all((i+1,n) in images for i,n in enumerate(split))}
        np.savez_compressed(home/f'quantity-product-{bank}'/f'{ident}-samples.npz',**samples)
    return ident,library,labels,splits


@torch.inference_mode()
def run(home):
    if not json.loads((home/'quantity-product-836/exam.json').read_text())['qualified']:return
    out=home/'quantity-product-840';out.mkdir(exist_ok=True)
    with ProcessPoolExecutor(4) as pool:rows=list(pool.map(layout,[(home,c,k,840) for c in range(4) for k in range(6)]))
    ids,lib,labels,splits=map(np.array,zip(*rows));cells=ids%1000000//10000
    questions=np.array(list(cartesian((3,4,5),repeat=2)));targets=questions.prod(1)
    with np.load(home/'quantity-binary-addition/results/binary.npz') as z:weights=z['weights']
    all_hits=[];chosen=[]
    for s in (0,1):
        w=weights[s,0];observed=product(home/'quantity-product-head',s,'observed');shuffled=product(home/'quantity-product-head',s,'shuffled')
        entries=[];choices=[]
        for i in range(len(ids)):
            parts=lib[i,s,np.arange(1,4),splits[i]-1]
            deck=addition(w,addition(w,parts[:,0],parts[:,1]),parts[:,2])
            j,k=np.where((cells[:,None]!=cells[None,:])&(cells[:,None]!=cells[i])&(cells[None,:]!=cells[i]))
            a=lib[j[:,None],s,0,questions[:,0]-1];b=lib[k[:,None],s,0,questions[:,1]-1]
            pred=np.stack((observed(a,b),shuffled(a,b),a+b,2*np.maximum(a,b),a*b),axis=-1)
            d=abs(pred[...,None]-deck)
            best=d==d.min(-1,keepdims=True)
            credit=(best*(labels[i]==targets[:,None])[None,:,None]).sum(-1)/best.sum(-1)
            valid=(a>0)&(b>0)&np.all(parts>0)
            entries.append((credit*valid[:,:,None]).mean(0))
            choices.append(labels[i,d[:,-1,0].argmin(-1)].tolist())
        all_hits.append(entries);chosen.append(choices)
    h=np.array(all_hits);means=h.mean(1);per=h.reshape(2,4,6,9,5).mean(2)
    ref=bool(means[:,:,-1].min()>=.75 and per[:,[1,3],:,-1].min()>=.75)
    qualified=(means[:,:,0].min(0)>=.75)&(per[:,[1,3],:,0].min((0,1))>=.75)&((means[:,:,0]-means[:,:,1:4].max(-1)).min(0)>=.25)&ref
    report=dict(all_qualified=bool(qualified.all()),reference_qualified=ref,qualified_facts=qualified.tolist(),
                questions=questions.tolist(),methods=['observed','shuffled','addition','double larger','supplied product'],
                scores=means.tolist(),by_palette=per.tolist(),five_squared_choices=[np.unique(v,return_counts=True)[0].tolist() for v in chosen],layouts=ids.tolist())
    np.savez_compressed(out/'scores.npz',hits=h,ids=ids,library=lib,labels=labels,splits=splits)
    (out/'decision.json').write_text(json.dumps(report,indent=2)+'\n');print('broad card exam',ref,qualified,means[:,:,0],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path);run(p.parse_args().home.resolve())
