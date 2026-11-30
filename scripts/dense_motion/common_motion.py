"""Measure visible continuity between native detected regions under shared motion."""
import argparse
from collections import Counter
from pathlib import Path
import json
import numpy as np
import torch
from scipy.ndimage import map_coordinates
from dense_motion.three_cap_assembly import build,load,partition,window,record,Reject
from dense_motion.crowded_binding_data import candidates


def gap_features(start,pairs,frame,empty):
    image=abs(frame.astype(np.float32)-empty).max(-1)
    n=np.isfinite(start).all(-1).sum()
    out=[]
    for a,b in pairs:
        direction=start[b]-start[a]
        length=np.linalg.norm(direction)
        perp=np.array([-direction[1],direction[0]])/max(length,1.e-6)
        patch=start[a]+np.linspace(.4,.6,5)[:,None,None]*direction+np.array([-.5,0,.5])[None,:,None]*perp
        score=float(map_coordinates(image,patch.reshape(-1,2).T,order=1,mode='nearest').mean())
        other=[i for i in range(n) if i not in (a,b)]
        rel=start[other]-start[a]
        frac=(rel@direction)/max(length**2,1.e-6)
        blocked=np.any((frac>.1)&(frac<.9)&(abs(rel@perp)<=max(1.5,.15*length)))
        out.append((score,blocked))
    return np.array(out).reshape(-1,2)


@torch.inference_mode()
def calibrate_bank(root,c):
    home=root.parent
    train=home/'assembly-lesson/upload';nets=[load(home/'near-pair-fit',s,'near') for s in (0,1)]
    banks=[np.load(train/f'{c}-{s}.npz') for s in (0,1)]
    got=[[] for _ in nets];keys=[[] for _ in nets]
    for rank,ident in enumerate(banks[0]['ids']):
        scale=np.random.default_rng(421823+100*c+rank).uniform(.75,1.25)
        z=build(ident,c,rank,scale=scale,matched=True)
        frames=z['movies'][:,0].copy()
        delta=abs(frames.astype(np.int16)-z['empty']).max(-1)>10
        for s,net in enumerate(nets):
            for w,(logits,ch) in enumerate(zip(net(torch.from_numpy(frames)).numpy(),delta,strict=True)):
                masks=partition(logits,window(z))[0]
                masks=masks[(masks&ch).sum((1,2))>=.5*masks.sum((1,2))]
                pts=np.array([np.argwhere(m).mean(0) for m in masks]).reshape(-1,2)
                n,pairs,_=candidates(np.broadcast_to(pts,(5,*pts.shape)),16)
                got[s].extend(gap_features(pts,pairs,frames[w],z['empty']))
                keys[s].extend([[ident,w,a,b] for a,b in pairs])
    for s,b in enumerate(banks):
        np.testing.assert_array_equal(keys[s],b['key'])
        np.savez_compressed(root/f'train-{c}-{s}.npz',features=got[s],y=b['y'],keys=keys[s])


@torch.inference_mode()
def render(root,c):
    nets=[load(root.parent/'near-pair-fit',s,'near') for s in (0,1)]
    rejected=Counter();out={};ids=[]
    for rank in range(16):
        for at in range(1000):
            ident=424000000+c*200000+rank*1000+at
            try:
                views={(q,mode):build(ident,c,rank,scale=scale,matched=True,common_motion=bool(mode))
                       for q,scale in enumerate((.85,1.15)) for mode in (0,1)}
                break
            except Reject as e:rejected[str(e)]+=1
        else:raise RuntimeError((c,rank,rejected))
        ids.append(ident)
        for q in (0,1):
            act=views[q,0];shared=views[q,1]
            np.testing.assert_array_equal(act['movies'][:,0],shared['movies'][:,0])
            np.testing.assert_array_equal(act['departures'],shared['departures'])
            np.testing.assert_array_equal(act['material'],shared['material'])
            for mode,z in enumerate((act,shared)):
                if rank==0:
                    np.savez_compressed(root/f'example-{c}-{q}-{mode}.npz',movies=z['movies'],empty=z['empty'],departures=z['departures'])
                bank={}
                record(bank,z,rank,nets)
                for s in (0,1):
                    key=f'{rank}_{q}_{mode}_{s}'
                    pts=bank[f'{s}_{rank}']
                    out[key]=pts
                    out['gone_'+key]=bank[f'gone_{s}_{rank}']
                    out['physical_'+key]=z['physical']
                    for w,clip in enumerate(pts):
                        _,pairs,_=candidates(clip,16)
                        out[f'gap_{key}_{w}']=gap_features(clip[0],pairs,z['movies'][w,0],z['empty'])
    np.savez_compressed(root/f'cell-{c}.npz',ids=ids,**out)
    (root/f'render-{c}.json').write_text(json.dumps(dict(rejected=rejected))+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('camera',type=int);p.add_argument('--train',action='store_true')
    a=p.parse_args();(calibrate_bank if a.train else render)(a.root,a.camera)
