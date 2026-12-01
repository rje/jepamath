"""An independent five-frame raster setting for a frozen visual number code."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import label
import torch

from dense_motion.quantity_range import measure_clips

PALETTES=[((45,66,77),(240,183,91)),((215,201,171),(73,102,132)),
          ((58,72,63),(205,202,234)),((207,212,222),(129,68,58))]


def movie(rng,n,cell,empty,remove_index=None):
    for _ in range(100):
        weights=rng.uniform(.65,1.35,n);weights/=weights.sum()
        area=np.array([rng.uniform(175,340),rng.uniform(175,340)])[:,None]*weights
        triangle=rng.integers(0,2,n).astype(bool)
        ratios=rng.uniform(.8,1.6,n)
        speed=rng.uniform(-4,4,(n,2));angle=rng.uniform(-np.pi,np.pi,n)
        extent=np.sqrt(area.max(0)*np.where(triangle,2.,1.)*(ratios+1/ratios))*.5
        centers=[]
        for k in range(n):
            for _ in range(80):
                point=rng.uniform(22+extent[k]+abs(speed[k]),106-extent[k]-abs(speed[k]))
                if all(np.linalg.norm(point-prev)>extent[k]+extent[l]+np.linalg.norm(speed[k]-speed[l])+3 for l,prev in enumerate(centers)):
                    centers.append(point);break
            else:break
        if len(centers)!=n:continue
        clips=[];reduced=[]
        for t in np.linspace(0,1,5):
            a=((1-t)*area[0]+t*area[1])*np.where(triangle,2.,1.)
            wh=np.array([np.sqrt(a*ratios),np.sqrt(a/ratios)]).T
            image=Image.new('RGB',(384,384),PALETTES[cell][0]);draw=ImageDraw.Draw(image)
            if remove_index is not None:
                other=image.copy();draw_other=ImageDraw.Draw(other)
            for k in range(n):
                points=np.array([[-.5,.5],[0,-.5],[.5,.5]] if triangle[k] else [[-.5,-.5],[.5,-.5],[.5,.5],[-.5,.5]])*wh[k]
                c,s=np.cos(angle[k]),np.sin(angle[k])
                points=points@np.array([[c,s],[-s,c]])+centers[k]+(2*t-1)*speed[k]
                polygon=[tuple(v) for v in (3*points).round().astype(int)]
                draw.polygon(polygon,fill=PALETTES[cell][1])
                if remove_index is not None and k!=remove_index:
                    draw_other.polygon(polygon,fill=PALETTES[cell][1])
            frame=np.asarray(image.resize((128,128),Image.Resampling.BOX))
            fg=np.max(abs(frame.astype('i2')-empty),axis=-1)>10
            cc,num=label(fg,np.ones((3,3)))
            if num!=n or np.bincount(cc.ravel())[1:].min()<8:break
            clips.append(frame)
            if remove_index is not None:
                reduced.append(np.asarray(other.resize((128,128),Image.Resampling.BOX)))
        if len(clips)==5:return clips if remove_index is None else (clips,reduced)
    raise ValueError('insufficient readable trajectories')


def make(args):
    root,bank,cell,k=args
    ident=bank*1000000+10000*cell+k;out=root/f'{ident}.npz'
    if out.exists():return ident
    rng=np.random.default_rng([bank,cell,k]);empty=np.full((128,128,3),PALETTES[cell][0],dtype=np.uint8)
    try:clips=np.array([movie(rng,n,cell,empty) for n in range(2,9) for _ in range(2)])
    except ValueError:return None
    box=np.zeros((16,16),bool);box[2:14,2:14]=True
    hopper=np.zeros((128,128),bool);ring=hopper.copy();ring[:8]=True
    tmp=out.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,clips=clips,empty=empty,box=box,hopper=hopper,ring=ring)
    tmp.replace(out);return ident


def extract(args):
    root,ident=args;out=root/'values'/f'{ident}.npz'
    if out.exists():return
    torch.set_num_threads(1)
    with np.load(root/f'{ident}.npz') as z:
        clips=z['clips'];info={k:z[k] for k in ('empty','box','hopper','ring')}
    with np.load(root.parent/'quantity-unit-code/results/unit.npz') as z:w=z['w'][:,:,0]
    f=measure_clips(root.parent,clips,info,True)
    unit=np.einsum('itsf,sf->its',f['summed'],w).reshape(7,2,2,2)
    np.savez_compressed(out,unit=unit,groups=f['counts'].reshape(7,2,2,2),area=f['area'].reshape(7,2,2))


def run(home,bank):
    gate=home/('quantity-two-step-binary/independent/decision.json' if bank==772 else 'quantity-flat-772/operation/decision.json')
    if not gate.exists() or not json.loads(gate.read_text())['qualified']:return
    root=home/f'quantity-flat-{bank}';(root/'values').mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(6) as pool:
        draws=[(root,bank,c,k) for c in range(4) for k in range(8)]
        rows=list(pool.map(make,draws))
    admitted=[[i for i in rows[c*8:c*8+8] if i is not None] for c in range(4)]
    ids=[i for row in admitted for i in row[:6]]
    data=dict(qualified=len(ids)==24,selected=ids,per_cell=list(map(len,admitted)))
    (root/'admission.json').write_text(json.dumps(data,indent=2)+'\n')
    if not data['qualified']:return
    with ProcessPoolExecutor(4) as pool:list(pool.map(extract,[(root,i) for i in ids]))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path);p.add_argument('bank',type=int,choices=[772,774])
    a=p.parse_args();run(a.home.resolve(),a.bank)
