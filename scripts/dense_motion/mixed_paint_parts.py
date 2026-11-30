"""Repaint individual caps while preserving physical joins, equal total paint exposure and area."""
import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import binary_dilation

from dense_motion.close_pair_paint_data import HELD
from dense_motion.departure_forecast_data import build_chain, queries, Reject
from dense_motion.departure_forecast_score import one_world
from dense_motion.painted_appearance_score import networks
from dense_motion.four_cap_transfer import observed_pairs, patch_scores, batch_scores, components
from dense_motion.near_pair_score import matched, describe, draws

EDGES = ((1,0),(1,2),(1,3))


def pack(root,cell,panel=459):
    dest=root/f'cell-{cell}';dest.mkdir(parents=True,exist_ok=True)
    palette=np.c_[HELD[[0,2]],np.ones(2)]
    ids=[];rejects=Counter()
    for rank in range(16):
        ix=np.ones(4,dtype=int);ix[1]=0;ix[(0,2,3)[(cell*16+rank)%3]]=0
        patterns=[np.zeros(4,int),np.ones(4,int),ix,1-ix]
        for attempt in range(1000):
            ident=panel*1000000+cell*200000+rank*1000+attempt
            try:
                bank={'coats':patterns}
                for t in (0,1):
                    for p,coat in enumerate(patterns):
                        z=build_chain(ident,cell,rank,(.85,1.15)[rank%2],bool(t),4,graph='branch',cap_evidence=True,paint_override=palette[coat])
                        key=f'{t}_{p}_'
                        coords,owners,target=zip(*(queries(z,w) for w in range(8)))
                        for k in ('movies','cap_masks','empty','box','hopper','area'):bank[key+k]=z[k]
                        for k,x in [('coords',coords),('owner',owners),('events',target)]:bank[key+k]=np.stack(x)
                        for w,im in enumerate(z['departures']):bank[key+f'depart{w}']=im
                        if p:
                            ref=f'{t}_0_'
                            np.testing.assert_array_equal(bank[key+'owner'],bank[ref+'owner'])
                            np.testing.assert_array_equal(bank[key+'area'],bank[ref+'area'])
                            differ=(z['movies'][:,0]!=bank[ref+'movies'][:,0]).any(-1)
                            footprint=(z['cap_masks']|bank[ref+'cap_masks']).any(1)
                            support=np.stack([binary_dilation(m) for m in footprint])
                            if (differ&~support).any():raise Reject('paint difference beyond cap boundaries')
                            assert differ.any()
                break
            except Reject as err:rejects[str(err)]+=1
        else:raise RuntimeError((cell,rank,rejects))
        ids.append(ident);np.savez_compressed(dest/f'{ident}.npz',**bank)
        print(cell,rank,ident,sum(rejects.values()),flush=True)
    (dest/'manifest.json').write_text(json.dumps(dict(ids=ids,rejected=rejects))+'\n')


def predictions(v,world,z,app,mot):
    n,pairs,x,patch,y,_,ms=v
    anchors_xy=z['coords'][world];owner=z['owner'][world];caps=z['cap_masks'][world];event=z['events'][world]
    anchors=np.max(np.where(ms[:,anchors_xy[:,0],anchors_xy[:,1]],np.arange(n)[:,None],-1),axis=0,initial=-1)
    votes=(batch_scores(mot,np.array(x))<.5)&(patch_scores(app,patch,'full')<.5) if pairs else []
    out=[]
    for choice in (votes,y==0):
        count,group=components(n,[p for p,ok in zip(pairs,choice,strict=True) if ok])
        exact,_,_=one_world(group,anchors,owner,ms.sum((1,2)),(ms[:,None]&caps).sum((2,3)),(ms[:,None]&event).sum((2,3)),caps.sum((1,2)),event.sum((1,2)))
        close=[anchors[i]>=0 and anchors[j]>=0 and (group[anchors[i]]==group[anchors[j]])==(owner[i]==owner[j]) for i,j in EDGES]
        out.extend([count,len(set(owner)),exact.all(),exact.mean(),*(int(k) for k in close)])
    return [n==4 and matched(ms,caps).all(),*out]


@torch.inference_mode()
def evaluate(root,cell,finished,nets=None):
    dest=root/f'cell-{cell}';ids=json.loads((dest/'manifest.json').read_text())['ids']
    if nets is None:nets=[networks(root.parent/'painted-appearance',s,finished) for s in (0,1)]
    rows={};colors=[];truth=[]
    for ident in ids:
        with np.load(dest/f'{ident}.npz') as raw:
            colors.append([raw['coats'][2,i]==raw['coats'][2,j] for i,j in EDGES])
            truth.append([[o[i]==o[j] for i,j in EDGES] for o in raw['0_0_owner']])
            for t,p in product((0,1),range(4)):
                key=f'{t}_{p}_'
                z={k:raw[key+k] for k in ('movies','box','hopper','empty','coords','owner','cap_masks','events')}
                z['departures']=[raw[key+f'depart{w}'] for w in range(8)]
                for s,(det,mot,apps) in enumerate(nets):
                    obs=list(observed_pairs(z,det,return_masks=True))
                    for arm,net in apps.items():
                        if arm.endswith('2000'):continue
                        vals=[predictions(v,w,z,net,mot) for w,v in enumerate(obs)]
                        rows.setdefault(f'{s}_{t}_{p}_{arm}',[]).append(vals)
    np.savez_compressed(root/f'pred-{cell}-{int(finished)}.npz',ids=ids,same=colors,joined=truth,**rows)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('cell',type=int);p.add_argument('--render',action='store_true');p.add_argument('--finished',action='store_true')
    a=p.parse_args()
    if a.render:pack(a.root,a.cell)
    else:evaluate(a.root,a.cell,a.finished)
