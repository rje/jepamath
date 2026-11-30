"""Matched individual-cap repaints with four aligned physical outcomes per training example."""
from pathlib import Path
from itertools import combinations
from collections import Counter
import argparse
import json
import numpy as np
import torch
from dense_motion.close_pair_paint_data import color, HELD
from dense_motion.painted_appearance_score import networks
from dense_motion.four_cap_transfer import build_chain, observed_pairs, patches, Reject
from dense_motion.mixed_paint_parts import pack as held_branches
from dense_motion.covered_assemblies import stock
from dense_motion.conditional_image_data import BLUE


def paints(c,rank):
    a=color(c+188,rank)
    for i in range(128):
        b=color(c+229+i,rank+1)
        if np.linalg.norm(np.asarray(a[:3])-b[:3])>.36:
            break
    else:raise RuntimeError('Unable to find two distinct reserved-distance paints')
    palette=np.array([a,b])
    pair=list(combinations(range(4),2))[(rank+c)%6]
    mask=np.ones(4,int);mask[list(pair)]=0
    return palette,[palette[np.zeros(4,int)],palette[np.ones(4,int)],palette[mask],palette[1-mask]]


@torch.inference_mode()
def train_data(root,c):
    dest=root/'train';dest.mkdir(exist_ok=True,parents=True);study=root.parent/'painted-appearance'
    nets=[networks(study,s,False)[0] for s in (0,1)]
    banks=[dict(key=[],y=[],pictures=[]) for _ in nets]
    audit=[Counter() for _ in nets];ids=[];pigments=[];bad=Counter()
    for rank in range(48):
        colors,patterns=paints(c,rank);pigments.append(colors);scale=np.random.default_rng(460177+c*100+rank).uniform(.75,1.25)
        shape=('straight','bend')[(rank+c)%2]
        for at in range(1000):
            ident=460000000+c*200000+rank*1000+at
            try:
                films=[build_chain(ident,c,rank,scale,False,4,graph=shape,paint_override=p) for p in patterns]
                break
            except Reject as err:bad[str(err)]+=1
        else:raise RuntimeError((c,rank,bad))
        ids.append(ident)
        for s,(det,bank) in enumerate(zip(nets,banks,strict=True)):
            for w,(_,pairs,_,native,truth,_,masks) in enumerate(observed_pairs(films[0],det,return_masks=True)):
                if not pairs:continue
                points=np.stack([np.argwhere(m).mean(0) for m in masks])
                rgb=[native];labels=[truth]
                for z in films[1:]:
                    im=z['movies'][w,0];gone=abs(im.astype(np.int16)-z['departures'][w]).max(-1)>10
                    flag=(masks[:,None]&gone).sum((-1,-2))>=.5*masks.sum((-1,-2))[:,None]
                    known=flag.sum(1)==1;objects=flag.argmax(1)
                    labels.append(np.array([float(objects[i]!=objects[j]) if known[i] and known[j] else np.nan for i,j in pairs]))
                    rgb.append(patches(points,pairs,im,z['empty']))
                target=np.stack(labels);rgb=np.array(rgb)
                for i,(a,b) in enumerate(pairs):
                    audit[s]['candidates']+=1
                    y=target[:,i]
                    if not np.isfinite(y).all():audit[s]['unreadable']+=1;continue
                    if not (y==y[0]).all():audit[s]['disagree']+=1;continue
                    audit[s][('joined','separate')[int(y[0])]]+=1
                    bank['key'].append([ident,w,a,b]);bank['y'].append(y[0]);bank['pictures'].append(rgb[:,i])
        print(c,rank,ident,sum(bad.values()),flush=True)
    for s,b in enumerate(banks):
        assert set(np.asarray(b['key'])[:,0])==set(ids)
        np.savez_compressed(dest/f'{c}-{s}.npz',ids=ids,**b)
    (dest/f'audit-{c}.json').write_text(json.dumps(dict(ids=ids,counts=audit,pigments=np.array(pigments).tolist(),rejects=bad))+'\n')


def held_memory(root,c,panel=462):
    dest=root/'memory'/f'cell-{c}';dest.mkdir(parents=True,exist_ok=True)
    ids=[];bad=Counter();palette=np.c_[HELD[[0,2]],np.ones(2)]
    for rank in range(16):
        ix=np.zeros(3,int);ix[(rank+c)%3]=1
        for at in range(1800):
            ident=panel*1000000+c*200000+rank*1000+(at//1000)*65000+at%1000
            try:
                films=[stock(ident,c,rank,paint_override=p) for p in (None,BLUE,palette[ix],palette[1-ix])]
                break
            except Reject as err:bad[str(err)]+=1
        else:raise RuntimeError((c,rank,bad))
        ids.append(ident);z={k:films[0][k] for k in ('closed','empty','box','hopper')}
        for name,film in zip(('familiar','blue','mixed','inverse'),films,strict=True):
            np.testing.assert_array_equal(film['closed'],z['closed']);np.testing.assert_array_equal(film['empty'],z['empty'])
            z[name]=film['movies']
        np.savez_compressed(dest/f'{ident}.npz',**z);print(c,rank,ident,sum(bad.values()),flush=True)
    (dest/'manifest.json').write_text(json.dumps(dict(ids=ids,rejected=bad))+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('kind',choices=('train','branches','memory'));p.add_argument('cell',type=int);a=p.parse_args()
    if a.kind=='train':train_data(a.root,a.cell)
    elif a.kind=='branches':held_branches(a.root/'branches',a.cell,panel=461)
    else:held_memory(a.root,a.cell)
