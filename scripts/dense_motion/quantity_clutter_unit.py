"""Cross background motion and inventory thickness using matched equal-area event movies."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter
import torch
from dense_motion.quantity_flat_tiles import PALETTES
from dense_motion.quantity_density_exam import load_model
from dense_motion.quantity_product_source import peaks

OBS=(12,28)
METHODS=('first five scenery frames','eight preceding frames','same-time scenery only')


def tile_mask(n,thin):
    # Rank pixel centers by radius in an ellipse for an exact requested area.
    y,x=np.mgrid[-13:14,-13:14]
    d=(x/(2.7 if thin else 1.15))**2+y*y
    select=np.argsort(d.ravel(),kind='stable')[:n]
    return y.ravel()[select],x.ravel()[select]


def schedule(rng, ensure_clearance=False):
    plan=dict(sites=np.array([(y,x) for y in (18,48,78,108) for x in (32,64,96)])[rng.permutation(12)],
                offset=rng.integers(-2,3,(12,2)),phase=rng.uniform(0,6.28,(12,2)),rate=rng.uniform(.23,.61,(12,2)),
                count=int(rng.integers(3,7)),area=int(rng.integers(195,256)),reverse=bool(rng.integers(2)))
    if not ensure_clearance:return plan
    # Both endpoint strips must be clear even for the widest object at the smallest stock.
    # Apply a shared inward offset only when an actual registered endpoint would be hidden.
    for t in OBS:
        sites=plan['sites']+plan['offset']+np.rint(3*np.sin(plan['phase']+t*plan['rate'])).astype(int)
        for delta in ((0,) if t==OBS[0] else (-1,0,1)):
            count=plan['count']+delta
            for j in range(count):
                n=plan['area']//count+int(j<plan['area']%count)
                _,xx=tile_mask(n,True)
                a,b=sites[j,1]+np.array([xx.min(),xx.max()])
                if a<17 or b>=111:
                    plan['sites'][:,1]=np.where(plan['sites'][:,1]<64,plan['sites'][:,1]+3,
                        np.where(plan['sites'][:,1]>64,plan['sites'][:,1]-3,64))
                    return plan
    return plan


def make_scene(rng,c):
    bg,fg=PALETTES[c]
    texture=gaussian_filter(rng.normal(size=(128,128)),2)
    texture=texture/(texture.std()+1e-5)*15
    background=np.uint8(np.clip(np.array(bg)+texture[:,:,None],0,255))
    panel=np.clip(np.array(fg)*.8+rng.normal(0,4,(128,14,1)),0,255).astype('u1')
    return background,fg,panel


def movie(source,plan,thin,moving,delta):
    bg,fg,panel=source;frames=[];scenery=[];truth=[]
    for t in range(29):
        if moving:
            x=round(np.interp(t,[0,4,12,20,28],[3,3,111,57,3]))
            if plan['reverse']:x=114-x
        else:x=111 if plan['reverse'] else 3
        bgframe=bg.copy();bgframe[:,x:x+14]=panel;scenery.append(bgframe)
        frame=bg.copy();count=0 if t<5 else plan['count']+(delta if t>=17 else 0)
        sites=plan['sites']+plan['offset']+np.rint(3*np.sin(plan['phase']+t*plan['rate'])).astype(int)
        mask=np.zeros(bg.shape[:2],bool)
        for j in range(count):
            n=plan['area']//count+int(j<plan['area']%count)
            yy,xx=tile_mask(n,thin);cy,cx=sites[j];sy,sx=cy+yy,cx+xx
            if mask[sy,sx].any():raise ValueError('inventory overlaps')
            mask[sy,sx]=True;frame[sy,sx]=fg
        if t in OBS:
            assert mask.sum()==plan['area'] and not mask[:,x:x+14].any()
        frame[:,x:x+14]=panel;frames.append(frame);truth.append(count)
    return np.stack(frames),np.stack(scenery),np.array(truth)[list(OBS)]


@torch.inference_mode()
def board(args, models=None):
    home,bank,i=args;torch.set_num_threads(1);c=i//6
    rng=np.random.default_rng([bank,i,994]);plan=schedule(rng,ensure_clearance=bank>=1000);source=make_scene(rng,c)
    if models is None:
        models=[load_model(home/'quantity-high-stock','context',s) for s in (0,1)]
    rows=[];example={}
    for thin in (False,True):
        for moving in (False,True):
            for delta in (-1,0,1):
                frames,scene,true=movie(source,plan,thin,moving,delta)
                # No foreground is present in the calibration period.
                first=np.median(frames[:5],axis=0);inputs=[]
                for t in OBS:
                    refs=(first,np.median(frames[t-8:t],axis=0),scene[t])
                    inputs.extend(abs(frames[t]-ref.astype('f')).max(-1) for ref in refs)
                signal=np.stack(inputs).clip(0,48).astype('f')/48
                counts=[]
                for model in models:
                    heat=model(torch.tensor(signal[:,None])).square()[:,0].numpy()
                    counts.append(np.array([peaks(q) for q in heat]).reshape(2,3).T)
                rows.append((counts,true))
                if i==0 and delta==1:example[f'{int(thin)}-{int(moving)}']=frames[[0,*OBS]]
    if example:np.savez_compressed(home/f'quantity-sign-{bank}/clutter-samples.npz',**example)
    a,b=zip(*rows)
    return np.array(a).reshape(2,2,3,len(models),3,2),np.array(b).reshape(2,2,3,2)


def study(home,bank):
    folder=home/f'quantity-sign-{bank}';folder.mkdir(exist_ok=True)
    with ProcessPoolExecutor(6) as pool:rows=list(pool.map(board,[(home,bank,i) for i in range(24)]))
    pred,truth=map(np.array,zip(*rows));delta=np.diff(pred,axis=-1)[...,0]
    signed=(delta==np.array([-1,0,1])[None,None,None,:,None,None])
    event=signed[:,:,:,[0,2]].mean((0,3));false_alarm=(delta[:,:,:,1]!=0).mean(0)
    both=(pred==truth[:,:,:,:,None,None,:]).all(-1).mean((0,3))
    passes=((event>=.90)&(false_alarm<=.10)).all((0,1,2))
    d=dict(layouts=24,methods=METHODS,axes='regular/thin,static/moving,seed,method',
           qualified=passes.tolist(),signed_event=event.tolist(),false_alarm=false_alarm.tolist(),both_counts=both.tolist())
    np.savez_compressed(folder/'clutter.npz',pred=pred,truth=truth)
    (folder/'clutter.json').write_text(json.dumps(d,indent=2));print(bank,d['qualified'],event.round(3).tolist(),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path);args=p.parse_args()
    for bank in (994,996):study(args.home.resolve(),bank)
