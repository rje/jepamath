"""Test new readers with identical inputs, reference policies, and peak extraction."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch
from dense_motion.quantity_clutter_unit import board
from dense_motion.quantity_density_exam import load_model
from dense_motion.quantity_equal_paint import layout
from dense_motion.quantity_product_source import peaks

ARMS=('frozen','ordinary','mixed')


def models(home):
    return [load_model(home/('quantity-high-stock' if a=='frozen' else 'quantity-thin-removal'),
                       'context' if a=='frozen' else a,s) for s in (0,1) for a in ARMS]


def scene(args):return board(args,models(args[0]))


def painted(args):return layout(args,models(args[0]))


@torch.inference_mode()
def ordinary(args, readers=None):
    home,folder,ident,first=args
    with np.load(folder/f'{ident}.npz') as f:
        keep=f['box'].repeat(8,0).repeat(8,1)&~f['hopper']
        signal=(abs(f['clips'].astype('i2')-f['empty']).max(-1)*keep).clip(0,48).astype('f')/48
    truth=first+np.arange(len(signal))//2;rows=[]
    images=torch.from_numpy(signal.reshape(-1,1,128,128))
    for net in (models(home) if readers is None else readers):
        heat=torch.cat([net(x).square() for x in images.split(8)])[:,0].numpy()
        count=np.array([peaks(x) for x in heat]).reshape(len(signal),-1)
        rows.append(np.median(count,axis=1)==truth)
    return np.array(rows).reshape(2,3,-1)


def study(home,bank):
    dest=home/f'quantity-sign-{bank}';dest.mkdir(exist_ok=True);folder=home/'quantity-thin-removal'
    if bank in (1000,1002):
        with ProcessPoolExecutor(6) as pool:r=list(pool.map(scene,[(home,bank,i) for i in range(24)]))
        raw,truth=map(np.array,zip(*r));p=raw.reshape(24,2,2,3,2,3,3,2)
        delta=np.diff(p,axis=-1)[...,0]
        ok=delta==np.array([-1,0,1])[None,None,None,:,None,None,None]
        event=ok[:,:,:,[0,2]].mean((0,3));false=(delta[:,:,:,1]!=0).mean(0)
        both=(p==truth[:,:,:,:,None,None,None,:]).all(-1).mean((0,3))
        primary=event[...,0];gain=(primary[1,:,0,2]-primary[1,:,0,1]).mean()
        passed=(primary[...,2].min()>=.9 and false[...,2,0].max()<=.1 and
                (both[0,:,:,2,0]-both[0,:,:,0,0]).min()>=-.05000001 and gain>=.1)
        d=dict(qualified=bool(passed),arms=ARMS,axes='regular/thin,static/moving,seed,arm,reference',
               reference=['first five','preceding eight','same-time scenery'],gain_seed0=float(gain),
               event=event.tolist(),false_alarm=false.tolist(),both=both.tolist(),layouts=24)
        np.savez_compressed(dest/'thin-scores.npz',reads=p,truth=truth)
    elif bank==1004:
        sources=sorted((home/'quantity-independent-reader').glob('family-*.npz'))
        with ProcessPoolExecutor(8) as pool:r=list(pool.map(painted,[(home,bank,p,k) for p in sources for k in range(6)]))
        ids,raw,area=map(np.array,zip(*r));p=raw.reshape(len(raw),7,2,3,2)
        truth=np.arange(7)[None,:,None,None,None]+np.array([1,4])
        ok=(p==truth).all(-1)
        split=np.array([ok[ids%2==v].mean((0,1)) for v in (1,0)]);stock=ok.mean(0)
        d=dict(arms=ARMS,axes='donor split or stock,seed,arm',split=split.tolist(),stock=stock.tolist(),
               qualified=((split.min((0,1))>=.90)&(stock.min((0,1))>=.85)).tolist(),
               by_family={str(n):ok[ids==n].mean((0,1)).tolist() for n in np.unique(ids)})
        np.savez_compressed(dest/'thin-scores.npz',reads=p,ids=ids,area=area)
    else:
        d=dict(arms=ARMS,metrics={})
        for label,src,first in [('tile','quantity-density-tiles-794',2),('tray','quantity-density-tray-796',4)]:
            source=home/src;ids=json.loads((source/'admission.json').read_text())['selected']
            with ProcessPoolExecutor(6) as pool:r=np.array(list(pool.map(ordinary,[(home,source if first==2 else source/'films',i,first) for i in ids])))
            scores=r.mean((0,3))
            d['metrics'][label]=dict(exact=scores.tolist(),by_stock=r.reshape(len(ids),2,3,-1,2).mean((0,-1)).tolist(),
                retained=bool((scores[:,2]-scores[:,0]).min()>=-.05000001))
        d['qualified']=all(s['retained'] for s in d['metrics'].values())
    (dest/'thin.json').write_text(json.dumps(d,indent=2));print(bank,d['qualified'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path);p.add_argument('bank',type=int,choices=[1000,1002,1004,1006]);a=p.parse_args()
    study(a.home.resolve(),a.bank)
