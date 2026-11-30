"""Encode a registered RGB patch between native detected regions, paired with filmed departures."""
import argparse
from collections import Counter
from pathlib import Path
import json
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
import torch
from dense_motion.three_cap_assembly import build,load,partition,window,Reject
from dense_motion.crowded_binding_data import candidates
from dense_motion.common_motion import gap_features

PROFILES=((.28,.20),(.20,.15),(.36,.24))
LONG,TRANS=np.meshgrid(np.linspace(-.625,.625,24),np.linspace(-.5,.5,16))


def patches(points,pairs,image,empty,backmap=None):
    source=np.concatenate((image,empty),axis=-1).astype(np.float32)
    out=[]
    for a,b in pairs:
        delta=points[b]-points[a]
        xy=(points[a]+points[b])/2+LONG[:,:,None]*delta+TRANS[:,:,None]*np.array([-delta[1],delta[0]])
        if backmap is not None:xy=backmap(xy)
        # Stores image and empty reference losslessly to the nearest 8-bit value after interpolation.
        out.append(np.stack([map_coordinates(ch,xy.reshape(-1,2).T,order=1,mode='nearest').reshape(16,24)
                             for ch in source.transpose(2,0,1)]).round().astype(np.uint8))
    return out


@torch.inference_mode()
def observations(z,nets,ident):
    frames=z['movies'][:,0].copy()
    delta=abs(frames.astype(np.int16)-z['empty']).max(-1)>10
    for s,net in enumerate(nets):
        for w,(logits,ch) in enumerate(zip(net(torch.from_numpy(frames)).numpy(),delta,strict=True)):
            masks=partition(logits,window(z))[0];masks=masks[(masks&ch).sum((1,2))>=.5*masks.sum((1,2))]
            pts=np.array([np.argwhere(m).mean(0) for m in masks]).reshape(-1,2)
            n,pairs,_=candidates(np.broadcast_to(pts,(5,*pts.shape)),16)
            gone=abs(frames[w].astype(np.int16)-z['departures'][w]).max(-1)>10
            events=(masks[:,None]&gone).sum((-1,-2))>=.5*masks.sum((-1,-2))[:,None]
            target=[float(events[a].argmax()!=events[b].argmax()) if events[a].sum()==events[b].sum()==1 else np.nan for a,b in pairs]
            dist=cdist(pts,z['physical'][w]);a,b=linear_sum_assignment(dist)
            anchor=np.full(n,-1,int);valid=dist[a,b]<=4;anchor[a[valid]]=b[valid]
            yield s,w,n,np.array(pairs,int).reshape(-1,2),patches(pts,pairs,frames[w],z['empty']),target,gap_features(pts,pairs,frames[w],z['empty']),anchor


def pack(root,c,train,secondary=False):
    home=root.parent;nets=[load(home/'near-pair-fit',s,'near') for s in (0,1)]
    old=[np.load(home/'assembly-lesson/upload'/f'{c}-{s}.npz') for s in (0,1)] if train else None
    banks=[dict(ids=[],x=[],y=[],key=[],rows=[],gap=[],anchor=[]) for _ in (0,1)];bad=Counter()
    for rank in range(48 if train else 16):
        if train:
            ident=old[0]['ids'][rank];scale=np.random.default_rng(421823+100*c+rank).uniform(.75,1.25)
            variants={(0,0):build(ident,c,rank,scale=scale,matched=True)}
        elif secondary:
            ident=np.load(home/'common-motion'/f'cell-{c}.npz')['ids'][rank]
            variants={(q,0):build(ident,c,rank,scale=scale,matched=True,common_motion=True) for q,scale in enumerate((.85,1.15))}
        else:
            for at in range(1000):
                ident=425000000+c*200000+rank*1000+at
                try:
                    variants={(q,pr):build(ident,c,rank,scale=scale,matched=True,bridge_width=b,tab_fraction=t)
                              for q,scale in enumerate((.85,1.15)) for pr,(b,t) in enumerate(PROFILES)}
                    break
                except Reject as e:bad[str(e)]+=1
            else:raise RuntimeError((c,rank,bad))
        for bank in banks:bank['ids'].append(ident)
        for (q,pr),z in variants.items():
            if not (train or secondary) and rank==0:np.savez_compressed(root/'held'/f'example-{c}-{q}-{pr}.npz',movies=z['movies'],empty=z['empty'])
            for s,w,n,pairs,x,y,gap,anchor in observations(z,nets,ident):
                b=banks[s];b['rows'].append([ident,q,pr,w,n,len(x)])
                b['anchor'].extend(anchor)
                b['x'].extend(x);b['y'].extend(y);b['gap'].extend(gap)
                b['key'].extend([[ident,q,pr,w,a,j] for a,j in pairs])
    for s,b in enumerate(banks):
        if train:
            np.testing.assert_array_equal(np.array(b['key'])[:,[0,3,4,5]],old[s]['key'])
            np.testing.assert_array_equal(b['y'],old[s]['y'])
        np.savez_compressed(root/('upload' if train else 'secondary' if secondary else 'held')/f'{c}-{s}.npz',**b)
    (root/f'{"train" if train else "secondary" if secondary else "held"}-{c}.json').write_text(json.dumps(dict(rejected=bad))+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('c',type=int);p.add_argument('--train',action='store_true')
    p.add_argument('--secondary',action='store_true')
    a=p.parse_args();pack(a.root,a.c,a.train,a.secondary)
