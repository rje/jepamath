"""Independent, visibility-audited three-group scenes and matched two-group deletions."""
import argparse
from collections import Counter
from itertools import combinations,product
import json
from pathlib import Path

import numpy as np
import torch

from dense_motion.two_groups import (scene,box_tokens,hopper_px,window,rotation,overlap,
                                     render_rows,Reject,load,partition)


def build(ident,c,rank,direction=None,departures=False,balanced=False,resident=None,paint_override=None,all_poses=False):
    rng=np.random.default_rng(ident)
    b=scene(ident,c);tray=b.scene.box
    meta=dict(box=box_tokens(b));meta['hopper'],_=hopper_px(b,128,8)
    keep=window(meta)
    side=rng.uniform(.068,.086)
    angles=rng.uniform(0,2*np.pi)+np.arange(3)*(2*np.pi/3)
    centers=np.column_stack((np.cos(angles),np.sin(angles)))*side/np.sqrt(3)
    centers+=rng.uniform(-.003,.003,(3,2))+rng.uniform(-.008,.008,2)
    initial=rng.uniform(0,2*np.pi,3)
    dim=rng.uniform(.0115,.0155,(3,2)) if direction is None else rng.uniform(.009,.012,(3,2))
    band=rng.uniform(.005,.009,3) if direction is None else rng.uniform(.012,.0155,3)
    drift=rng.uniform(.015,.021,3) if direction is None else direction*rng.uniform(.008,.0105,3)
    if balanced:
        drift=np.sign(drift)*np.abs(drift).mean()
    turn=rng.choice((-1,1),3)*np.deg2rad(rng.uniform(25,40,3))
    motion=rotation(rng.uniform(0,2*np.pi))[:,0]*rng.uniform(.019,.031)
    paint=paint_override if paint_override is not None else ((.95,.54,.12,1.),(.26,.90,.55,1.))[rank%2]
    bounds=np.asarray(tray.inner_size)/2
    poses={}
    for j,loose,t in product(range(3),(0,1),range(5)):
        phase=max(0,t/2-1)
        angle=initial[j]+phase*turn[j]
        p=centers[j]+t/4*motion
        radial=rotation(angle)[:,0]*(dim[j,0]+band[j]+loose*drift[j]*phase)
        parts=[(p+sg*radial,dim[j],paint,angle) for sg in (-1,1)]
        if not loose:parts.append((p,np.array([band[j],dim[j,1]]),tray.color,angle))
        if resident is not None and j==2:
            center=centers[j]+(t/4*motion if resident=='translating' else 0)
            parts=[(center,dim[j],paint,initial[j])]
        if any(np.any(abs(x)+abs(rotation(a))@e>bounds-.004) for x,e,_,a in parts):raise Reject('outside tray geometry')
        poses[j,loose,t]=parts
    for i,j in combinations(range(3),2):
        for u,v,t in product((0,1),(0,1),range(5)):
            if any(overlap(a,d) for a in poses[i,u,t] for d in poses[j,v,t]):raise Reject('overlapping groups')
    empty=render_rows(b,[[]])[0];out=dict(**meta,empty=empty)
    for n in ((2,3) if resident is not None else (3,2)):
        worlds=list(product((0,1),repeat=n))
        if resident is not None and n==3:
            worlds=[(*w,0) for w in product((0,1),repeat=2)]
        movies=[];truth=[];futures=[];pose_truth=[]
        for world in worlds:
            scenes=[];removed=[]
            for t in range(5):
                row=[];cap_ids=[]
                for j,loose in enumerate(world):
                    cap_ids.extend(range(len(row),len(row)+(1 if resident is not None and j==2 else 2)))
                    row.extend(poses[j,loose,t])
                scenes.append(row)
                removed.extend([row[:i]+row[i+1:] for i in cap_ids])
            bundle=render_rows(b,scenes+removed)
            ims=bundle[:5]
            if ((abs(ims.astype(np.int16)-empty).max(-1)>10)&~keep).any():raise Reject('outside observed tray')
            deletions=bundle[5:].reshape(5,len(cap_ids),128,128,3)
            if resident is not None and n==3:
                assert np.array_equal(deletions[:,-1],out['movies2'][len(movies)])
            masks=(abs(ims[:,None].astype(np.int16)-deletions).max(-1)>10)
            if (masks.sum((-1,-2))<12).any() or (masks.sum(1)>1).any():raise Reject('unresolved cap removal')
            if departures:
                members=[item for j,loose in enumerate(world) for item in (
                    [[p] for p in poses[j,loose,0]] if loose else [poses[j,loose,0]])]
                trials=[[p for j,item in enumerate(members) if j!=excluded for p in item]
                        for excluded in range(len(members))]
                trials.extend([scenes[0]]*(2*n-len(members)))
                futures.append(render_rows(b,trials))
            if all_poses:
                pose_truth.append(np.array([[np.argwhere(cap).mean(0) for cap in pose] for pose in masks]))
            movies.append(ims);truth.append(np.stack([np.argwhere(v).mean(0) for v in masks[0]]))
        out[f'movies{n}']=np.stack(movies);out[f'physical{n}']=np.stack(truth)
        if all_poses:out[f'all_physical{n}']=np.stack(pose_truth)
        if departures:out[f'departures{n}']=np.stack(futures)
    return out


@torch.inference_mode()
def pack(root,c,paired=False,base=None,opposed=False):
    base=base or (412 if paired else 411)
    home=next(d for d in root.resolve().parents if (d/'near-pair-fit').is_dir())
    nets=[load(home/'near-pair-fit',s,'near') for s in (0,1)]
    folders=[root/'outward',root/'inward'] if paired else [root]
    if opposed:folders.append(root/'opposed')
    stores=[{'ids':[],'physical2':[],'physical3':[]} for _ in folders];bad=Counter()
    for folder in folders:folder.mkdir(exist_ok=True,parents=True)
    for rank in range(16):
        for at in range(1800):
            ident=base*1000000+c*200000+rank*1000+(at//1000)*65000+at%1000
            try:
                directions=[1,-1] if paired else [None]
                if opposed:
                    assert paired
                    signs=np.array([1,-1,(-1)**(rank//2)])*(-1)**(rank+c)
                    directions.append(signs)
                variants=[build(ident,c,rank,direction=k,balanced=opposed) for k in directions]
                break
            except Reject as e:bad[str(e)]+=1
        else:raise RuntimeError((c,rank,bad))
        if paired:
            for n in (2,3):
                right=variants[0][f'movies{n}']
                for v in variants[1:]:
                    left=v[f'movies{n}']
                    assert np.array_equal(right[:,0],left[:,0]) and np.array_equal(right[0],left[0])
        for data,folder,z in zip(stores,folders,variants,strict=True):
            data['ids'].append(ident)
            if rank==0:np.savez_compressed(folder/f'example-{c}.npz',**z)
            for n in (2,3):
                data[f'physical{n}'].append(z[f'physical{n}'])
                ims=z[f'movies{n}'].reshape(-1,128,128,3)
                ch=abs(ims.astype(np.int16)-z['empty']).max(-1)>10
                for s,net in enumerate(nets):
                    loc=[]
                    for logits,change in zip(net(torch.from_numpy(ims)).numpy(),ch,strict=True):
                        masks=partition(logits,window(z))[0]
                        masks=masks[(masks&change).sum((1,2))>=.5*masks.sum((1,2))]
                        loc.append(np.array([np.argwhere(m).mean(0) for m in masks]).reshape(-1,2))
                    pts=np.full((len(loc),max(map(len,loc)),2),np.nan)
                    for i,v in enumerate(loc):pts[i,:len(v)]=v
                    data[f'{s}_{n}_{rank}']=pts.reshape(2**n,5,-1,2)
        print(c,rank,ident,sum(bad.values()),flush=True)
    for folder,data in zip(folders,stores,strict=True):
        np.savez_compressed(folder/f'cell-{c}.npz',**data)
    (root/f'render-{c}.json').write_text(json.dumps(dict(rejected=dict(bad)))+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path);p.add_argument('camera',type=int)
    p.add_argument('--paired',action='store_true')
    p.add_argument('--base',type=int)
    p.add_argument('--opposed',action='store_true')
    a=p.parse_args();pack(a.root,a.camera,a.paired,a.base,a.opposed)
