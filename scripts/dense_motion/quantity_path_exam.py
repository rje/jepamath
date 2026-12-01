"""Apply frozen tray arithmetic to consecutive moves on an oriented visual path."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from dense_motion.quantity_path_camera import stage
from dense_motion.quantity_print_exam import net
from dense_motion.quantity_signed_print_exam import (
    VALUES, addresses, dictionary, interpret, printed,
)

ARMS=('pairing', 'transfer', 'unpaired', 'given glyphs', 'given positions')
SLICES=('all','opposing','large move','return to the starting point')


def models(home,seed):
    result=[]
    for name in ARMS[:3]:
        chk=torch.load(home/'quantity-two-worlds/results'/f'{seed}-{name}.pt',weights_only=True,map_location='cpu')
        w=chk['net']['weight'].numpy()[0]/5
        result.append((lambda xy,w=w:xy@w,chk['coef'].numpy()))
    return result


def ends(read):
    end,start=np.broadcast_arrays(read[None,:],read[:,None])
    return np.stack([end,start],axis=-1)


def word(d,addr,ref,transform,reverse=False):
    deck=ends(ref)[0]  # Actual forward relocations from the visible origin.
    teaching=ends(ref).transpose(1,0,2).reshape(-1,2)
    values,valid=interpret(d,addr,deck,teaching,transform,reverse)
    return values,valid & np.isfinite(ref).all()


def nearest(distance):
    # Reject equidistant valid alternatives and failed visual reads.
    idx=distance.argmin(-1);best=distance.min(-1,keepdims=True)
    return idx, np.isfinite(best[...,0]) & ((distance==best).sum(-1)==1)


def groups():
    a,b,o=np.meshgrid(VALUES,VALUES,np.arange(11),indexing='ij')
    inside=lambda x:(x>=0)&(x<=10)
    legal=inside(o+a)&inside(o+a+b)
    paired=legal&inside(o-a)&inside(o-a+b)
    return a,b,o,legal,paired


A,B,O,LEGAL,PAIRED=groups()
MASKS=[np.ones((21,21),bool),A[:,:,0]*B[:,:,0]<0,
       np.maximum(abs(A[:,:,0]),abs(B[:,:,0]))>=4,(A[:,:,0]+B[:,:,0]==0)&(A[:,:,0]!=0)]


def score(correct,include):
    multi=include.sum(2)>=2
    complete=(correct|~include).all(2)
    return [complete[multi&m].mean() for m in MASKS]


def run_arm(arm,ranks,ds,refs,addr,model,order,menu):
    transform,coef=model
    if arm=='given positions':
        ranks=np.arange(11);refs=np.tile(ranks,(3,1))
    raw=ends(ranks);values=transform(raw)-transform(raw[0,0])
    valid=np.isfinite(raw).all(-1)&np.isfinite(ranks[0])
    values=values[:,menu];valid=valid[:,menu]
    y,vy=word(ds[1],addr[1],refs[1],transform)
    answer,va=word(ds[2],addr[2],refs[2],transform)
    y=y[B+10];vy=vy[B+10]

    def written(latent):
        dist=abs(latent[...,None]-answer[order])
        k,ok=nearest(dist)
        return VALUES[order[k]],ok&va.all()

    def choose(start,asked):
        dist=np.where(valid[start],abs(values[start]-asked[...,None]),np.inf)
        k,ok=nearest(dist)
        return menu[k],np.take_along_axis(values[start],k[...,None],axis=-1)[...,0],ok

    joint=np.ones(O.shape,bool)
    for flip in (False,True):
        x,vx=word(ds[0],addr[0],refs[0],transform,flip)
        m1,u,ok1=choose(O,x[A+10]);m2,v,ok2=choose(m1,y)
        result,ok=written(coef[0]*u+coef[1]*v+coef[2])
        mid=O-A if flip else O+A
        joint &= (m1==mid)&(m2==mid+B)&(result==mid+B-O)&ok&ok1&ok2&vx[A+10]&vy
    # Direct film task gives the three observed frames in temporal order.
    ordered=np.argsort(menu);table=values[:,ordered];available=valid[:,ordered]
    mid=np.clip(O+A,0,10);last=np.clip(O+A+B,0,10)
    result,ok=written(coef[0]*table[O,mid]+coef[1]*table[mid,last]+coef[2])
    film=(result==A+B)&ok&available[O,mid]&available[mid,last]
    return np.array([score(film,LEGAL),score(joint,PAIRED)])


@torch.inference_mode()
def exam(home,bank):
    folder=home/f'quantity-sign-{bank}'
    if bank==968 and not json.loads((home/'quantity-sign-966/path.json').read_text())['qualified']:return
    if not (folder/'path-camera.npz').exists():stage(home,bank)
    if not json.loads((folder/'path-camera.json').read_text())['qualified']:return
    with np.load(folder/'path-camera.npz') as f:camera=f['ranks']
    camera=np.where(camera>=0,camera,np.nan)
    readers=[net(home/'quantity-print-fit/results',s,'tracked') for s in (0,1)]
    fits=[models(home,s) for s in (0,1)]
    rng=np.random.default_rng([bank,201]);scores=[]
    for i in range(24):
        refs=[c*6+rng.integers(6) for c in rng.permutation([j for j in range(4) if j!=i//6])]
        ds=[dictionary(rng) for _ in refs];order=rng.permutation(21);menu=rng.permutation(11)
        board=[]
        for face in (0,1):
            scans=[printed(rng,face,d) for d in ds]
            per_seed=[]
            for s in (0,1):
                observed=[addresses(img,d,readers[s],False) for img,d in zip(scans,ds)]
                given=[addresses(img,d,None,True) for img,d in zip(scans,ds)]
                per_seed.append([run_arm(arm,camera[i,s],ds,camera[refs,s],given if arm=='given glyphs' else observed,
                                         fits[s][j if j<3 else 0],order,menu) for j,arm in enumerate(ARMS)])
            board.append(per_seed)
        scores.append(board)
    scores=np.array(scores)
    v=scores.mean(0);held=scores.reshape(4,6,*v.shape).mean(1)[[1,3]]
    # Compare on each held palette, seed and font. Opposing moves are a primary slice.
    def gates(x):
        target=x[...,0,:,:2]
        return bool(target.min()>=.95 and min((target-x[...,j,:,:2]).min() for j in (1,2))>=.25)
    d=dict(qualified=gates(held),methods=ARMS,slices=SLICES,tasks=['film to print','fixed print, two sign teachings'],
           axes='font,seed,method,task,slice',mean=v.tolist(),held_by_palette=held.tolist(),
           groups_by_slice=[[int(((incl.sum(2)>=2)&m).sum()) for m in MASKS] for incl in (LEGAL,PAIRED)],
           layouts=24,individual_film_walks=int(LEGAL.sum()),paired_walks=int(PAIRED.sum()))
    np.savez_compressed(folder/'path-scores.npz',scores=scores)
    (folder/'path.json').write_text(json.dumps(d,indent=2))
    print(bank,d['qualified'],d['groups_by_slice'],'worst held per arm and task',held[...,0].min((0,1,2)).tolist(),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path);p.add_argument('banks',type=int,nargs='+');args=p.parse_args()
    for bank in args.banks:exam(args.home.resolve(),bank)
