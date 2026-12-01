"""Crop the effect of one physical removal in each of two visual settings."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import label


def patch(frame,reduced,keep):
    delta=np.abs(frame.astype('i2')-reduced).max(-1)*keep
    fg=delta>10
    cc,n=label(fg,np.ones((3,3)))
    if n!=1:raise ValueError(f'Removal has {n} changed regions')
    yy,xx=np.where(fg);cy,cx=yy.mean(),xx.mean()
    y=int(round(cy))-16;x=int(round(cx))-16
    assert yy.min()>=y and yy.max()<y+32 and xx.min()>=x and xx.max()<x+32
    return np.pad(delta,16)[y+16:y+48,x+16:x+48].clip(0,48).astype('u1'),[cy-y,cx-x]


def stage(home):
    tile=home/'quantity-tile-removals-778'
    src=home/'quantity-successor-source';red=home/'quantity-successor-reduced'
    valid=np.array(json.loads((red/'admission.json').read_text())['ids']).flatten()
    cells=valid%1000000//10000
    trayids=np.concatenate([valid[cells==c][:12] for c in range(4)])
    pilots=json.loads((tile/'preflight.json').read_text());assert pilots['qualified']
    tileids=[r['ident'] for r in pilots['rows']]
    assert set(np.array(tileids)%1000000//10000)=={0,2}
    crops=[];centers=[]
    for family,ids in enumerate((trayids,tileids)):
        rows=[];means=[]
        for i in ids:
            if family:
                with np.load(tile/f'{i}.npz') as z:full,reduced=z['full'],z['reduced']
                keep=np.ones((128,128),bool)
            else:
                with np.load(src/'films'/f'{i}.npz') as a,np.load(red/'films'/f'{i}.npz') as b:
                    full,reduced=a['clips'],b['clips'];keep=a['box'].repeat(8,0).repeat(8,1)&~a['hopper']
            for k in range(8):
                for t in (0,4):
                    crop,center=patch(full[k,t],reduced[k,t],keep)
                    rows.append(crop);means.append(center)
        crops.append(rows);centers.append(means)
    crops=np.array(crops);assert crops.shape==(2,768,32,32)
    root=home/'quantity-mixed-density';dest=root/'upload';dest.mkdir(parents=True,exist_ok=True)
    path=dest/'patches.npz';np.savez_compressed(path,patches=crops,centers=np.array(centers,dtype='f'))
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    Path(__file__).with_name('density-inputs.sha256').write_text(digest+'\n')
    (root/'preflight.json').write_text(json.dumps(dict(qualified=True,examples_per_family=768,
        teaching_layouts_per_family=48,tile_palettes=[0,2],held_palettes=[1,3],sha256=digest),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path);stage(p.parse_args().home.resolve())
