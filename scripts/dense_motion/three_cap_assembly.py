"""A physical object with three visible lobes and independently removable neighbors."""
import argparse,json
from collections import Counter
from itertools import product
from pathlib import Path
import numpy as np
import torch
from dense_motion.third_group_data import scene,box_tokens,hopper_px,rotation,window,render_rows,load,partition,Reject


def camera_view(b,view):
    if view!='reference':
        cam=b.scene.camera;target=np.array(cam.lookat);v=np.array(cam.pos)-target
        az=np.arctan2(v[1],v[0]);tilt=np.arctan2(np.linalg.norm(v[:2]),v[2])
        if view=='azimuth':az+=np.deg2rad(55)
        elif view=='tilt':tilt=np.deg2rad(32)
        elif view=='intermediate':tilt=np.deg2rad(24)
        elif view=='steep':tilt=np.deg2rad(38);az+=np.deg2rad(30)
        else:raise ValueError(view)
        offset=np.linalg.norm(v)*np.array([np.sin(tilt)*np.cos(az),np.sin(tilt)*np.sin(az),np.cos(tilt)])
        cam=cam.model_copy(update=dict(pos=tuple(target+offset)))
        b=b.model_copy(update=dict(scene=b.scene.model_copy(update=dict(camera=cam))))
    return b


def build(ident,c,rank,scale=1.,matched=False,with_removals=False,common_motion=False,bridge_width=.28,tab_fraction=.20,touching=False,outward=False,view="reference",site=None,paint_override=None,departure_geometry=False):
    rng=np.random.default_rng(ident if site is None else ident+3089*site);b=scene(ident,c)
    b=camera_view(b,view)
    meta=dict(camera_pos=np.array(b.scene.camera.pos),camera_target=np.array(b.scene.camera.lookat),box=box_tokens(b));meta['hopper'],_=hopper_px(b,128,8)
    keep=window(meta);tray=b.scene.box;limits=np.asarray(tray.inner_size)/2
    radius=rng.uniform(.0095,.013);thick=rng.uniform(.01,.014)
    gap=rng.uniform(.022,.029,2)
    theta=rng.uniform(0,2*np.pi);turn=rng.choice((-1,1))*np.deg2rad(rng.uniform(25,40))
    motion=rotation(rng.uniform(0,2*np.pi))[:,0]*rng.uniform(.019,.031)
    center=rng.uniform(-.025,.025,2)
    signs=np.array([(-1)**rank,(-1)**(rank//2)])
    step=signs*rng.uniform(.012,.017,2)
    paint=paint_override if paint_override is not None else ((.95,.54,.12,1.),(.26,.90,.55,1.))[(rank+c)%2]
    coats=np.broadcast_to(np.asarray(paint),(3,4))
    if site is not None:
        center=center*.16+np.array([(-.073,.073)[site],0.])
        theta=np.pi/2+.12*np.sin(theta)
        motion*=.4
        meta['geometry']=[]
    if departure_geometry:meta['departure_geometry']=[]
    radius*=scale;thick*=scale;gap*=scale;step*=scale
    if matched:step=np.sign(step)*np.minimum(abs(step),.45*gap)
    if outward:step=abs(step)
    if common_motion:step=np.zeros_like(step)
    height=.009*scale
    empty=render_rows(b,[[]],height)[0];movies=[];physical=[];departs=[];allmasks=[]
    material=[];statistics=[];survivors=[];center_paths=[]
    for loose in product((0,1),repeat=2):
        stages=[];removals=[]
        for t in range(5):
            ang=theta+max(t/2-1,0)*turn;axis=rotation(ang)[:,0];mid=center+t/4*motion
            lengths=2*radius+gap+np.array(loose)*step*max(t/2-1,0)
            positions=[mid-lengths[0]*axis,mid,mid+lengths[1]*axis]
            if common_motion:center_paths.append(positions)
            pieces=[(p,np.array([radius,thick]),tuple(coat),ang) for p,coat in zip(positions,coats,strict=True)]
            owned=[0,loose[0],sum(loose)]
            for j,open_gap in enumerate(loose):
                if touching:
                    # Common visible topology in every assignment. Ownership differs only
                    # in how the native pieces move and which ones are removed together.
                    half_length=gap[j]/4
                    if open_gap and t>2 and not common_motion:
                        if lengths[j]-2*radius-gap[j]<=0:raise Reject('loose contact failed to open')
                    for end,sg in ((j,1),(j+1,-1)):
                        pos=positions[end]+sg*(radius+half_length)*axis
                        pieces.append((pos,np.array([half_length,bridge_width*thick]),tray.color,ang))
                        owned.append(owned[end])
                elif not open_gap:
                    width=thick*(bridge_width if matched else 1.)
                    bridge=((positions[j]+positions[j+1])/2,np.array([gap[j]/2,width]),tray.color,ang)
                    pieces.append(bridge);owned.append(owned[j])
                elif matched:
                    # Total area is invariant to the split. Each tab moves with its own cap.
                    length=tab_fraction*gap[j]
                    clearance=lengths[j]-2*radius-2*length
                    if clearance<=.001:raise Reject('loose tabs touch')
                    for end,sg in ((j,1),(j+1,-1)):
                        tab=(positions[end]+sg*(radius+length/2)*axis,np.array([length/2,bridge_width/(2*tab_fraction)*thick]),tray.color,ang)
                        pieces.append(tab);owned.append(owned[end])
            areas=4*np.prod(np.stack([q[1] for q in pieces]),axis=1)
            material.append([areas.sum(),areas.sum()*2*height,areas[:3].sum(),areas[:3].sum()*2*height])
            if any(np.any(abs(p)+abs(rotation(a))@e>limits-.004) for p,e,_,a in pieces):raise Reject('outside tray geometry')
            stages.append(pieces);removals.extend([pieces[:j]+pieces[j+1:] for j in range(3)])
            if t==0:
                futures=[[v for j,v in zip(owned,pieces,strict=True) if j!=index] for index in range(sum(loose)+1)]
                if departure_geometry:meta['departure_geometry'].append(futures.copy())
                futures.extend([pieces]*(3-len(futures)))
        if site is not None:meta['geometry'].append(stages)
        raw=render_rows(b,stages+removals+futures,height)
        if with_removals:
            # Each shape retains the same owner at every observed pose.
            nitems=sum(loose)+1
            after=[[piece for k,piece in zip(owned,stage,strict=True) if k!=removed]
                   for removed in range(nitems) for stage in stages]
            after=render_rows(b,after,height).reshape(nitems,5,128,128,3)
            np.testing.assert_array_equal(after[:,0],raw[-3:][:nitems])
            if nitems==1:np.testing.assert_array_equal(after[0],np.broadcast_to(empty,after[0].shape))
            survivors.append(after)
        ims=raw[:5];delta=abs(ims.astype(np.int16)-empty).max(-1)>10
        if (delta&~keep).any():raise Reject('outside tray mask')
        masks=abs(ims[:,None].astype(np.int16)-raw[5:20].reshape(5,3,128,128,3)).max(-1)>10
        if (masks.sum((-1,-2))<12).any() or (masks.sum(1)>1).any():raise Reject('cap visibility')
        if sum(loose)==0 and not np.array_equal(raw[-3],empty):raise Reject('whole assembly removal')
        yy,xx=np.where(delta[0])
        statistics.append([masks[0].sum(),delta[0].sum(),(np.ptp(yy)+1)*(np.ptp(xx)+1)])
        movies.append(ims);allmasks.append(masks[0]);departs.append(raw[-3:])
        physical.append(np.stack([np.argwhere(m).mean(0) for m in masks[0]]))
    if matched:
        np.testing.assert_allclose(np.asarray(material),np.broadcast_to(material[0],(20,4)),rtol=1e-12,atol=0)
    if common_motion:
        paths=np.array(center_paths).reshape(4,5,3,2)
        np.testing.assert_array_equal(paths,np.broadcast_to(paths[0],paths.shape))
    if with_removals:meta['after_movies']=np.concatenate(survivors)
    return dict(**meta,material=np.array(material).reshape(4,5,4),image_area=np.array(statistics),empty=empty,movies=np.stack(movies),physical=np.stack(physical),departures=np.stack(departs),start_masks=np.stack(allmasks))


def record(out,z,rank,nets):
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
        record(out,z,rank,nets)
    np.savez_compressed(root/f'cell-{c}.npz',**out)
    (root/f'render-{c}.json').write_text(json.dumps(dict(rejected=bad))+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('camera',type=int)
    a=p.parse_args();run(a.root,a.camera)
