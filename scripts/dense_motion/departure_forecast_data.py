"""Assemble cap queries and future removal observations, separate from pre-action features."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
import torch
from dense_motion.four_cap_transfer import build_chain,load,Reject,observed_pairs

SETTINGS=(('straight',False),('straight',True),('branch',False),('branch',True),(None,True))


def queries(z,w):
    caps=z['cap_masks'][w];area=caps.sum((1,2))
    coords=[]
    for cap in caps:
        pix=np.argwhere(cap);coords.append(pix[np.argmin(np.square(pix-pix.mean(0)).sum(1))])
    coords=np.array(coords);ys,xs=coords.T
    gone=abs(z['movies'][w,0].astype(np.int16)-z['departures'][w]).max(-1)>10
    changed=gone[:,ys,xs];frac=(gone[:,None]&caps).sum((2,3))/area
    if not np.all(changed.sum(0)==1):raise Reject('ambiguous query pixel')
    if np.any(frac[changed]<.90) or np.any(frac[~changed]>.10):raise Reject('ambiguous future cap footprint')
    if np.any(changed.sum(1)==0):raise Reject('unaddressed future')
    owners=changed.argmax(0)
    assert len(set(owners))==1+w.bit_count()
    event_material=gone[owners]&caps.any(0)
    return coords,owners,event_material


def collect(ident,c,rank):
    clips={}
    for q,scale in enumerate((.85,1.15)):
        for i,(graph,touch) in enumerate(SETTINGS):
            z=build_chain(ident,c,rank,scale,touch,4,graph=graph,expansion='matched' if graph is None else None,cap_evidence=True)
            clips[q,i]=(z,[queries(z,w) for w in range(8)])
    return clips


@torch.inference_mode()
def pack(root,c):
    nets=[load(root.parent/'near-pair-fit',s,'near') for s in (0,1)]
    keys=('ids','rows','pair','x','patch','y','anchors','owner','cap_area','event_area','region_area','cap_overlap','event_overlap')
    banks=[{k:[] for k in keys} for _ in nets];bad=Counter()
    for rank in range(16):
        for at in range(1000):
            ident=441000000+c*200000+rank*1000+at
            try:clips=collect(ident,c,rank);break
            except Reject as e:bad[str(e)]+=1
        else:raise RuntimeError((c,rank,bad))
        for b in banks:b['ids'].append(ident)
        for (q,i),(z,actions) in clips.items():
            for s,(net,b) in enumerate(zip(nets,banks,strict=True)):
                for w,obs in enumerate(observed_pairs(z,net,return_masks=True)):
                    n,pairs,x,rgb,y,known,m=obs;coords,owner,target=actions[w];caps=z['cap_masks'][w]
                    ys,xs=coords.T;hit=m[:,ys,xs]
                    assert (hit.sum(0)<=1).all() and not (m.sum(0)>1).any()
                    anchors=np.max(np.where(hit,np.arange(n)[:,None],-1),axis=0,initial=-1)
                    b['rows'].append([ident,q,i,w,n,len(pairs),known])
                    for k,v in (('pair',pairs),('x',x),('patch',rgb),('y',y),('region_area',m.sum((1,2))),
                                ('cap_overlap',(m[:,None]&caps).sum((2,3))),('event_overlap',(m[:,None]&target).sum((2,3)))):
                        b[k].extend(v)
                    for k,v in (('anchors',anchors),('owner',owner),('cap_area',caps.sum((1,2))),('event_area',target.sum((1,2)))):
                        b[k].append(v)
                    if c==rank==s==q==0 and i in (3,4) and w in (1,3,6):
                        np.savez_compressed(root/f'example-{i}-{w}.npz',start=z['movies'][w,0],motion=z['movies'][w,-1],
                            future=z['departures'][w][owner],coords=coords,region=m,anchors=anchors,owner=owner,pair=pairs,x=x,patch=rgb)
    for s,b in enumerate(banks):np.savez_compressed(root/'held'/f'{c}-{s}.npz',**b)
    (root/f'cell-{c}.json').write_text(json.dumps(dict(ids=banks[0]['ids'],rejected=bad))+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('c',type=int)
    args=p.parse_args();pack(args.root,args.c)
