"""A physical object with three visible lobes and independently removable neighbors."""
import argparse,json
from collections import Counter
from itertools import product
from pathlib import Path
import numpy as np
import torch
from dense_motion.third_group_data import scene,box_tokens,hopper_px,rotation,window,render_rows,load,partition,Reject


def build(ident,c,rank):
    rng=np.random.default_rng(ident);b=scene(ident,c)
    meta=dict(box=box_tokens(b));meta['hopper'],_=hopper_px(b,128,8)
    keep=window(meta);tray=b.scene.box;limits=np.asarray(tray.inner_size)/2
    radius=rng.uniform(.0095,.013);thick=rng.uniform(.01,.014)
    gap=rng.uniform(.022,.029,2)
    theta=rng.uniform(0,2*np.pi);turn=rng.choice((-1,1))*np.deg2rad(rng.uniform(25,40))
    motion=rotation(rng.uniform(0,2*np.pi))[:,0]*rng.uniform(.019,.031)
    center=rng.uniform(-.025,.025,2)
    signs=np.array([(-1)**rank,(-1)**(rank//2)])
    step=signs*rng.uniform(.012,.017,2)
    paint=((.95,.54,.12,1.),(.26,.90,.55,1.))[(rank+c)%2]
    empty=render_rows(b,[[]])[0];movies=[];physical=[];departs=[];allmasks=[]
    for loose in product((0,1),repeat=2):
        stages=[];removals=[]
        for t in range(5):
            ang=theta+max(t/2-1,0)*turn;axis=rotation(ang)[:,0];mid=center+t/4*motion
            lengths=2*radius+gap+np.array(loose)*step*max(t/2-1,0)
            positions=[mid-lengths[0]*axis,mid,mid+lengths[1]*axis]
            pieces=[(p,np.array([radius,thick]),paint,ang) for p in positions]
            owned=[0,loose[0],sum(loose)]
            for j,open_gap in enumerate(loose):
                if not open_gap:
                    bridge=((positions[j]+positions[j+1])/2,np.array([gap[j]/2,thick]),tray.color,ang)
                    pieces.append(bridge);owned.append(owned[j])
            if any(np.any(abs(p)+abs(rotation(a))@e>limits-.004) for p,e,_,a in pieces):raise Reject('outside tray geometry')
            stages.append(pieces);removals.extend([pieces[:j]+pieces[j+1:] for j in range(3)])
            if t==0:
                futures=[[v for j,v in zip(owned,pieces,strict=True) if j!=index] for index in range(sum(loose)+1)]
                futures.extend([pieces]*(3-len(futures)))
        raw=render_rows(b,stages+removals+futures)
        ims=raw[:5];delta=abs(ims.astype(np.int16)-empty).max(-1)>10
        if (delta&~keep).any():raise Reject('outside tray mask')
        masks=abs(ims[:,None].astype(np.int16)-raw[5:20].reshape(5,3,128,128,3)).max(-1)>10
        if (masks.sum((-1,-2))<12).any() or (masks.sum(1)>1).any():raise Reject('cap visibility')
        if sum(loose)==0 and not np.array_equal(raw[-3],empty):raise Reject('whole assembly removal')
        movies.append(ims);allmasks.append(masks[0]);departs.append(raw[-3:])
        physical.append(np.stack([np.argwhere(m).mean(0) for m in masks[0]]))
    return dict(**meta,empty=empty,movies=np.stack(movies),physical=np.stack(physical),departures=np.stack(departs),start_masks=np.stack(allmasks))


@torch.inference_mode()
def run(root,c):
    nets=[load(root.parent/'near-pair-fit',s,'near') for s in (0,1)]
    out={'ids':[],'physical':[]};bad=Counter()
    for rank in range(16):
        for at in range(1000):
            ident=418000000+c*200000+rank*1000+at
            try:z=build(ident,c,rank);break
            except Reject as err:bad[str(err)]+=1
        else:raise RuntimeError((c,rank,bad))
        out['ids'].append(ident);out['physical'].append(z['physical'])
        if rank==0:np.savez_compressed(root/f'example-{c}.npz',**z)
        ims=z['movies'].reshape(-1,128,128,3);delta=abs(ims.astype(np.int16)-z['empty']).max(-1)>10
        for s,net in enumerate(nets):
            pts=[];events=[]
            for i,(pred,ch) in enumerate(zip(net(torch.from_numpy(ims)).numpy(),delta,strict=True)):
                m=partition(pred,window(z))[0];m=m[(m&ch).sum((1,2))>=.5*m.sum((1,2))]
                pts.append(np.array([np.argwhere(r).mean(0) for r in m]).reshape(-1,2))
                if i%5==0:
                    dep=abs(ims[i].astype(np.int16)-z['departures'][i//5]).max(-1)>10
                    events.append((m[:,None]&dep).sum((-1,-2))>=.5*m.sum((-1,-2))[:,None])
            loc=np.full((len(pts),max(map(len,pts)),2),np.nan);ev=np.zeros((4,loc.shape[1],3),bool)
            for i,p in enumerate(pts):loc[i,:len(p)]=p
            for i,e in enumerate(events):ev[i,:len(e)]=e
            out[f'{s}_{rank}']=loc.reshape(4,5,-1,2);out[f'gone_{s}_{rank}']=ev
    np.savez_compressed(root/f'cell-{c}.npz',**out)
    (root/f'render-{c}.json').write_text(json.dumps(dict(rejected=bad))+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('camera',type=int)
    a=p.parse_args();run(a.root,a.camera)
