"""Generate crowded clips and derive pair supervision from observed post-departure pixels."""
import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
import torch

from dense_motion.two_groups import build, WORLDS, Reject,load,partition,window
from dense_motion.two_groups_score import tracks


def candidates(frames,radius=12):
    p,v=tracks(frames);n=p.shape[1]
    pairs=[(a,b) for a,b in combinations(range(n),2) if np.linalg.norm(p[0,a]-p[0,b])<=radius]
    return n,pairs,pair_features(p,v,pairs)


def pair_features(p,v,pairs):
    n=p.shape[1]
    features=[]
    for a,b in pairs:
        center=p[0,[a,b]].mean(0)
        # Select alternative tracks by initial distance to candidate center, an observable quantity.
        other=sorted((i for i in range(n) if i not in (a,b)),key=lambda i:np.linalg.norm(p[0,i]-center))[:2]
        z=np.zeros((9,4,3),np.float32)
        for k,i in enumerate([a,b,*other]):
            z[:,k,:2]=(p[:,i]-center)/32
            z[:,k,2]=v[:,i]
        features.append(z)
    return features


@torch.inference_mode()
def pack(root,c,train):
    base,n=(409,24) if train else (410,16)
    folder=root/('upload' if train else 'held');folder.mkdir(parents=True,exist_ok=True)
    nets=[load(root.parent/'near-pair-fit',s,'near') for s in (0,1)]
    ids=[];bad=Counter();records=[{} for s in nets]
    for rank in range(n):
        for at in range(1500):
            sid=base*1000000+c*200000+(at//1000)*70000+rank*1000+at%1000
            try:z=build(sid,c,rank,varied_axes=True,departures=True);break
            except Reject as e:bad[str(e)]+=1
        else:raise RuntimeError((c,rank,bad))
        ids.append(sid)
        if rank==0 and not train:np.savez_compressed(folder/f'example-{c}.npz',**z)
        ims=z['movies'].reshape(-1,128,128,3)
        ch=abs(ims.astype(np.int16)-z['empty']).max(-1)>10
        for s,net in enumerate(nets):
            reg=[]
            for logits,change in zip(net(torch.from_numpy(ims)).numpy(),ch,strict=True):
                masks=partition(logits,window(z))[0]
                reg.append(masks[(masks&change).sum((1,2))>=.5*masks.sum((1,2))])
            for d in range(2):
                for w,world in enumerate(WORLDS):
                    masks=reg[20*d+5*w:20*d+5*w+5]
                    pts=[np.array([np.argwhere(m).mean(0) for m in stage]).reshape(-1,2) for stage in masks]
                    bank=np.full((5,max(map(len,pts)),2),np.nan)
                    for j,pt in enumerate(pts):bank[j,:len(pt)]=pt
                    count,pairs,xx=candidates(bank)
                    drop=abs(z['movies'][d,w,0].astype(np.int16)-z['departures'][d,w]).max(-1)>10
                    gone=(masks[0][:,None]&drop).sum((-1,-2))>=.5*masks[0].sum((-1,-2))[:,None]
                    known={}
                    truth=np.stack([np.argwhere(m).mean(0) for m in z['masks'][d,w,0]])
                    dist=cdist(pts[0],truth)
                    aa,bb=linear_sum_assignment(dist)
                    for i,j in zip(aa,bb,strict=True):
                        if dist[i,j]<=4:known[i]=j
                    row=records[s]
                    row.setdefault('scene',[]).append((sid,d,w,count))
                    for (a,b),feat in zip(pairs,xx,strict=True):
                        target=float(gone[a].argmax()!=gone[b].argmax()) if gone[a].sum()==gone[b].sum()==1 else np.nan
                        physical=np.nan
                        if a in known and b in known:
                            i,j=known[a],known[b]
                            physical=float(i//2!=j//2 or world[i//2])
                        for key,val in [('x',feat),('y',target),('audit',physical),('key',(sid,d,w,a,b))]:
                            row.setdefault(key,[]).append(val)
    for s,row in enumerate(records):
        # Keep physical audit labels separate from cloud training inputs.
        audit=np.asarray(row.pop('audit'));y=np.asarray(row['y']);valid=np.isfinite(y)&np.isfinite(audit)
        np.savez_compressed(root/f'{base}-audit-{c}-{s}.npz',audit=audit,keys=row['key'])
        print(c,s,'labeled',np.isfinite(y).mean(),'mapped agreement',(y[valid]==audit[valid]).mean(),flush=True)
        np.savez_compressed(folder/f'{c}-{s}.npz',ids=ids,**row)
    (root/f'{base}-render-{c}.json').write_text(json.dumps(dict(rejected=dict(bad)))+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('camera',type=int)
    p.add_argument('--train',action='store_true')
    a=p.parse_args();pack(a.root,a.camera,a.train)
