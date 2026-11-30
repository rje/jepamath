"""Four motion-identical alternatives until loose caps start to separate."""
import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path

import numpy as np
import torch

from dense_motion.three_covers import load, partition, window
from inventory_static.render import (scene, Reject, box_tokens, hopper_px, episode,
                                    RustBackend, jepamath_engine, downsample)

WORLDS = list(product((0,1), repeat=2))


def rotation(theta):
    a,b=np.cos(theta),np.sin(theta)
    return np.array([[a,-b],[b,a]])


def overlap(a,b):
    # The separating-axis test uses each oriented rectangle's two face normals.
    p,ext,_,angle=a
    q,dim,_,other=b
    A,B=rotation(angle),rotation(other)
    axes=np.concatenate((A,B),axis=1)
    return np.all(abs((p-q)@axes) <= ext@abs(A.T@axes)+dim@abs(B.T@axes)+.0005)


def render_rows(b, rows,half_height=.009,lids=(),*,output_size=128):
    tray=b.scene.box
    engines=[]
    for row in rows:
        specs=[(np.array(tray.center)+p,.02,'box') for p,*_ in row]
        specs.extend((np.array(tray.center)+p,.02,'box') for p,_ in lids)
        ep=episode(b,'two moving groups',specs)
        if lids:
            # These are prescribed shutter poses. A free lid would settle onto the
            # hidden stock during preroll and change the image of the closed tray.
            ep=ep.model_copy(update=dict(physics=ep.physics.model_copy(update=dict(preroll=0.))))
        objs=[o.model_copy(update=dict(shape='box',size=(*ext,half_height),color=col,
              start_quat=(np.cos(a/2),0.,0.,np.sin(a/2)),start_pos=(*o.start_pos[:2],tray.wall_thickness+half_height)))
              for o,(_,ext,col,a) in zip(ep.objects[:len(row)],row,strict=True)]
        for o,(_,ext) in zip(ep.objects[len(row):],lids,strict=True):
            objs.append(o.model_copy(update=dict(shape='box',size=(*ext,.003),color=(.31,.38,.43,1.),
                                                 start_quat=(1.,0.,0.,0.),start_pos=(*o.start_pos[:2],tray.wall_thickness+.033))))
        engines.append(RustBackend(ep.model_copy(update={'objects':objs}),None).eng)
    return np.concatenate([downsample(jepamath_engine.render_batch(engines[i:i+40])[0],output_size)
                           for i in range(0,len(engines),40)])


def build(ident,c,rank,apart=False,varied_axes=False,departures=False):
    rng=np.random.default_rng(ident)
    b=scene(ident,c); tray=b.scene.box
    meta=dict(box=box_tokens(b));meta['hopper'],_=hopper_px(b,128,8)
    keep=window(meta)
    across=np.eye(2)[(rank+c)%2];along=across[::-1]
    jitter=np.zeros(2)
    if varied_axes:
        axes_rng=np.random.default_rng(ident+74519)
        turn=rotation(axes_rng.uniform(-np.pi,np.pi))
        across,along=turn@across,turn@along
        jitter=np.deg2rad(axes_rng.uniform(-65,65,2))
    center=rng.uniform(-.01,.01,2)
    offset=rng.uniform(-.009,.009,2)
    dims=rng.uniform(.0115,.0155,(2,2)); band=rng.uniform(.005,.009,2)
    move=rng.uniform(.019,.031)
    drift=rng.uniform(.015,.021,2)
    sign=rng.choice((-1,1),2)
    angle=sign*np.deg2rad(rng.uniform(25,40,2))
    initial=np.arctan2(along[1],along[0])
    paint=((.95,.54,.12,1.),(.26,.90,.55,1.))[rank%2]
    limits=np.asarray(tray.inner_size)/2
    def parts(spacing,t,j,loose):
        phase=max(0,2*t-1)
        origin=center+(2*j-1)*spacing/2*across+along*offset[j]+t*move*across*(-1 if apart and j==0 else 1)
        rot=initial+jitter[j]+angle[j]*phase
        axis=rotation(rot)[:,0]
        mid=dims[j,0]+band[j]+loose*phase*drift[j]
        caps=[(origin+i*mid*axis,dims[j],paint,rot) for i in (-1,1)]
        if not loose:
            caps.append((origin,np.array([band[j],dims[j,1]]),tray.color,rot))
        return caps
    def render(rows):
        return render_rows(b,rows)
    empty=render([[]])[0]
    movies=[];masks=[];futures=[]
    for spacing in (rng.uniform(.115,.13),rng.uniform(.052,.068)):
        rows=[]
        for world in WORLDS:
            for t in np.linspace(0,1,5):
                left,right=[parts(spacing,t,j,world[j]) for j in (0,1)]
                for p,ext,_,rot in left+right:
                    if np.any(abs(p)+abs(rotation(rot))@ext>limits-.004):raise Reject('outside tray geometry')
                if any(overlap(a,b) for a in left for b in right):raise Reject('overlapping groups')
                rows.append(left+right)
        raw=render(rows).reshape(4,5,128,128,3)
        if ((abs(raw.astype(np.int16)-empty).max(-1)>10) & ~keep).any():raise Reject('outside observed tray')
        # Individual cap removals verify observation support through the whole clip.
        removed=[]
        for w,world in enumerate(WORLDS):
            for t in np.linspace(0,1,5):
                left,right=[parts(spacing,t,j,world[j]) for j in (0,1)]
                pair=left+right
                removed.extend([pair[:i]+pair[i+1:] for i in (0,1,len(left),len(left)+1)])
        removed=render(removed).reshape(4,5,4,128,128,3)
        visible=abs(raw[:,:,None].astype(np.int16)-removed).max(-1)>10
        if (visible.sum((-1,-2))<12).any() or (visible.sum(2)>1).any():raise Reject('cap visibility during motion')
        if departures:
            scenes=[]
            for world in WORLDS:
                groups=[parts(spacing,0,j,world[j]) for j in (0,1)]
                physical=[item for group,loose in zip(groups,world,strict=True)
                          for item in ([[p] for p in group] if loose else [group])]
                states=[[p for i,item in enumerate(physical) if i!=removed for p in item]
                        for removed in range(len(physical))]
                states += [groups[0]+groups[1]]*(4-len(states))
                scenes.extend(states)
            futures.append(render(scenes).reshape(4,4,128,128,3))
        movies.append(raw);masks.append(visible)
    return dict(**meta,empty=empty,movies=np.stack(movies),masks=np.stack(masks),
                **({"departures":np.stack(futures)} if departures else {}))


@torch.inference_mode()
def pack(root,c,paired=False):
    networks=[load(root.parent/'near-pair-fit',s,'near') for s in (0,1)]
    folders=[root] if not paired else [root/"common",root/"apart"]
    for f in folders:f.mkdir(parents=True,exist_ok=True)
    ids=[];fail=Counter();banks=[{} for f in folders]
    for rank in range(16):
        for at in range(700):
            ident=(408000000 if paired else 406000000)+c*200000+rank*1000+at
            try:
                variants=[build(ident,c,rank,apart=i==1) for i in range(len(folders))]
                break
            except Reject as e:fail[str(e)]+=1
        else:raise RuntimeError((c,rank,fail))
        ids.append(ident)
        if paired:
            for w in range(4):
                for d in range(2):
                    assert np.array_equal(variants[0]['movies'][d,w,0],variants[1]['movies'][d,w,0])
        for folder,rows,z in zip(folders,banks,variants,strict=True):
            if rank==0:np.savez_compressed(folder/f'example-{c}.npz',**z)
            # Per-pixel masks for measuring track identity are never used by inference.
            centers=np.stack([np.argwhere(m).mean(0) for m in z['masks'].reshape(-1,128,128)]).reshape(2,4,5,4,2)
            rows.setdefault('physical',[]).append(centers[:,:,0])
            rows.setdefault('physical_movie',[]).append(centers)
            ims=z['movies'].reshape(-1,128,128,3)
            changes=abs(ims.astype(np.int16)-z['empty']).max(-1)>10
            for s,net in enumerate(networks):
                loc=[]
                for pred,ch in zip(net(torch.from_numpy(ims)).numpy(),changes,strict=True):
                    reg=partition(pred,window(z))[0]
                    reg=reg[(reg&ch).sum((1,2))>=.5*reg.sum((1,2))]
                    loc.append(np.array([np.argwhere(m).mean(0) for m in reg]).reshape(-1,2))
                maxn=max(map(len,loc))
                points=np.full((len(loc),maxn,2),np.nan)
                for i,p in enumerate(loc): points[i,:len(p)]=p
                rows.setdefault(f'{s}_{rank}',[]).append(points.reshape(2,4,5,maxn,2))
    for folder,rows in zip(folders,banks,strict=True):
        np.savez_compressed(folder/f'cell-{c}.npz',ids=ids,**rows)
    (root/f'render-{c}.json').write_text(json.dumps(dict(rejected=dict(fail)))+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('camera',type=int)
    p.add_argument('--paired',action='store_true')
    a=p.parse_args()
    pack(a.root,a.camera,a.paired)
