"""Read an oriented path from detected landmarks and a moving token."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import center_of_mass, label, maximum_filter
import torch

from dense_motion.quantity_density_exam import load_model
from dense_motion.quantity_flat_tiles import PALETTES


def render(rng, cell, layout):
    size=224
    bg,fg=PALETTES[cell]
    base=Image.new('RGB',(size,size),bg); rail=base.copy()
    angle=rng.uniform(-np.pi,np.pi)
    axis=np.array([np.cos(angle),np.sin(angle)])
    normal=np.array([-axis[1],axis[0]])
    gaps=rng.uniform(14,18,10)
    distance=np.r_[0,np.cumsum(gaps)]-gaps.sum()/2
    marks=112+rng.uniform(-8,8,2)+distance[:,None]*axis+rng.uniform(-.7,.7,(11,1))*normal
    ink=ImageDraw.Draw(rail)
    for x,y in marks:
        r=rng.uniform(2,3.1)
        ink.ellipse((x-r,y-r,x+r,y+r),fill=fg)
    side=rng.choice([-1,1])*8
    frames=[]
    for x,y in marks+side*normal:
        r=3.5
        im=rail.copy();draw=ImageDraw.Draw(im)
        if layout%2:draw.polygon([(x-r,y),(x,y-r),(x+r,y),(x,y+r)],fill=fg)
        else:draw.ellipse((x-r,y-r,x+r,y+r),fill=fg)
        frames.append(np.array(im))
    return np.array(base),np.array(rail),np.stack(frames)


def centers(heat):
    mask=(heat>=.4)&(maximum_filter(heat,5)==heat)
    cc,n=label(mask,np.ones((3,3)))
    if not n:return np.empty((0,2))
    return np.array(center_of_mass(mask,cc,np.arange(1,n+1)))


def read(marks,tokens,cal):
    ranks=np.full(len(tokens),-1)
    if len(marks)<2 or any(len(tokens[i])!=1 for i in cal):return ranks
    origin=marks.mean(0)
    axis=np.linalg.svd(marks-origin,full_matrices=False)[2][0]
    sign=np.sign((tokens[cal[1]][0]-tokens[cal[0]][0])@axis)
    if not sign:return ranks
    axis=axis*sign; scale=np.sort((marks-origin)@axis)
    for j,token in enumerate(tokens):
        if len(token)!=1:continue
        dist=abs(scale-(token[0]-origin)@axis)
        if (dist==dist.min()).sum()==1:ranks[j]=dist.argmin()
    return ranks


@torch.inference_mode()
def board(args):
    home,bank,i=args
    torch.set_num_threads(1)
    rng=np.random.default_rng([bank,i,966]);c,k=divmod(i,6)
    bg,rail,frames=render(rng,c,k)
    # Random storage order keeps the renderer's ordinal out of the camera read.
    ids=rng.permutation(len(frames));at=np.argsort(ids)
    calib=int(rng.integers(10));cal=at[[calib,calib+1]]
    images=np.concatenate(([rail],frames[ids]))
    backgrounds=np.concatenate(([bg],np.broadcast_to(rail,frames.shape)))
    signal=abs(images.astype('i2')-backgrounds).max(-1).clip(0,48).astype('f')/48
    ranks=[];counts=[]
    for s in (0,1):
        model=load_model(home/'quantity-high-stock','context',s)
        heat=torch.cat([model(x).square() for x in torch.tensor(signal[:,None]).split(4)])[:,0].numpy()
        marks,*tokens=map(centers,heat)
        ranks.append(read(marks,tokens,cal)[at])
        counts.append([len(marks),*[len(tokens[j]) for j in at]])
    if k==0:np.savez_compressed(home/f'quantity-sign-{bank}'/f'path-{c}.npz',frames=frames,rail=rail)
    return ranks,counts


def stage(home,bank):
    folder=home/f'quantity-sign-{bank}';folder.mkdir(exist_ok=True)
    with ProcessPoolExecutor(4) as pool:rows=list(pool.map(board,[(home,bank,i) for i in range(24)]))
    ranks,counts=map(np.array,zip(*rows));scores=ranks==np.arange(11)
    np.savez_compressed(folder/'path-camera.npz',ranks=ranks,counts=counts)
    summary=dict(qualified=bool(scores.mean((0,2)).min()>=.95),
        positions=scores.mean((0,2)).tolist(),complete=scores.all(2).mean(0).tolist(),
        marks=(counts[:,:,0]==11).mean(0).tolist(),single=(counts[:,:,1:]==1).mean((0,2)).tolist(),
        layouts=len(rows),stops=11)
    (folder/'path-camera.json').write_text(json.dumps(summary,indent=2));print(bank,summary,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path);p.add_argument('bank',type=int);a=p.parse_args()
    stage(a.home.resolve(),a.bank)
