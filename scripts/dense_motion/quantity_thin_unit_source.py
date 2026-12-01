"""Matched filmed removals of ordinary and narrow textured objects for density fine-tuning."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation,gaussian_filter,label


def silhouette(y,x,cy,cx,area,aspect,angle):
    a=(x-cx)*np.cos(angle)+(y-cy)*np.sin(angle)
    b=-(x-cx)*np.sin(angle)+(y-cy)*np.cos(angle)
    distance=a*a/aspect+b*b*aspect
    idx=np.argsort(distance.ravel())[:area]
    mask=np.zeros_like(y,dtype=bool);mask.flat[idx]=True
    components,n=label(mask,np.ones((3,3)))
    if n>1:
        mask=components==components.flat[distance.argmin()]
        while mask.sum()<area:
            edge=binary_dilation(mask,structure=np.ones((3,3)))&~mask
            mask.flat[np.where(edge,distance,np.inf).argmin()]=True
    return mask


def lesson(idx):
    rng=np.random.default_rng([998,idx,772]);y,x=np.indices((32,32))
    area=int(rng.integers(10,86));aspect=rng.uniform(1.,1.7);angle=rng.uniform(0,np.pi)
    thin=rng.uniform(4.,min(15.,np.pi*12**2/area))
    cy,cx=rng.uniform(14.,17.,2)
    regular=silhouette(y,x,cy,cx,area,aspect,angle)
    narrow=silhouette(y,x,cy,cx,area,thin,angle) if idx%2 else regular.copy()
    union=regular|narrow
    if union[[0,-1],:].any() or union[:,[0,-1]].any():raise ValueError('Clipped target')
    base=rng.integers(50,190,3)+gaussian_filter(rng.normal(0,28,(32,32,3)),(1.3,1.3,0))
    empty=np.clip(base,0,255).astype('u1');after=empty.copy()
    occupied=union.copy()
    for _ in range(int(rng.integers(1,5))):
        yy,xx=rng.uniform(0,31,2)
        site=silhouette(y,x,yy,xx,int(rng.integers(10,49)),rng.uniform(1,2.5),rng.uniform(0,np.pi))
        if (occupied&site).any():continue
        after[site]=rng.integers(15,241,3);occupied|=site
    texture=np.clip(base+rng.choice([-1,1],3)*rng.uniform(25,110,3)+rng.normal(0,4,(32,32,1)),0,255).astype('u1')
    read=lambda v:np.abs(v.astype('i2')-empty).max(2).clip(0,48).astype('u1')
    arrays=[];samples=[]
    for mask in (regular,narrow):
        full=after.copy();full[mask]=texture[mask]
        delta=np.any(after!=full,axis=-1)
        if not np.array_equal(delta,mask) or label(delta,np.ones((3,3)))[1]!=1:raise ValueError('Removal shape')
        isolated=empty.copy();isolated[delta]=full[delta]
        center=np.array(np.where(delta)).mean(1).astype('f')
        arrays.append((read(full),read(after),read(isolated),center));samples.append((full,after))
    return arrays,samples


def stage(home):
    folder=home/'quantity-thin-removal';upload=folder/'upload';upload.mkdir(parents=True,exist_ok=True)
    rows=[];samples=[]
    for i in range(768):
        data,sample=lesson(i);rows.append(data)
        if i in (0,1,3,7):samples.append(sample)
    values={key:np.stack([[r[a][j] for r in rows] for a in range(2)])
            for j,key in enumerate(('before','after','patches','centers'))}
    path=upload/'paired-removals.npz';np.savez_compressed(path,**values)
    np.savez_compressed(folder/'examples.npz',rgb=np.array(samples))
    assert np.array_equal(values['before'][0,::2],values['before'][1,::2])
    d=dict(qualified=True,layouts=768,arms=['ordinary control','half thin'],matched_originals=384,
           sha256=hashlib.sha256(path.read_bytes()).hexdigest(),inputs='relative RGB before and after one filmed removal; location from visible change')
    (folder/'preflight.json').write_text(json.dumps(d,indent=2));print(d,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path);args=p.parse_args();stage(args.home.resolve())
