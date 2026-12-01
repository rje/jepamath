"""Estimate ordinary movement from foreground matching the color of each region's interior."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
import torch

from dense_motion.motion_evidence_held import window
from dense_motion.native_forecast_groups import pair_features
from dense_motion.native_marker_recovery import nearby_pairs,readers
from dense_motion.repaint_extra_links import forest
from dense_motion.repaint_folded_predict import regions
from dense_motion.repaint_folded_transfer import load_rows,trained
from dense_motion.repaint_onset_ceiling import result
from dense_motion.repaint_split_ranking import weighted_points
from dense_motion.sideways_contact_transfer import render,settings,coatings


def centers_from_color(frame,empty,masks,native,fallback):
    estimates=[[],[],[]]
    for mask,center,ordinary in zip(masks,native,fallback,strict=True):
        coords=np.argwhere(mask)
        order=np.argsort(((coords-center)**2).sum(1),kind='stable')
        core=order[:max(3,(len(order)+2)//3)]
        rgb=frame[mask].astype(float)
        tray=empty[mask].astype(float)
        direction=np.median(rgb[core],axis=0)-tray
        change=rgb-tray
        alpha=np.clip((change*direction).sum(1)/(direction**2).sum(1).clip(1),0,1)
        residual=change-alpha[:,None]*direction
        weight=alpha*np.exp(-np.mean(residual**2,axis=1)/(2*12**2))
        seed=hashlib.blake2b(coords.tobytes()+rgb.tobytes()+tray.tobytes(),digest_size=8).digest()
        permuted=np.random.default_rng(int.from_bytes(seed,'little')).permutation(weight)
        for j,w in enumerate((weight,permuted)):
            estimates[j].append(np.average(coords,axis=0,weights=w) if w.sum()>=1 else ordinary)
        estimates[2].append(coords[core].mean(0))
    return [np.array(v).reshape(-1,2) for v in estimates]


def observation(home,movie,empty,keep,s):
    sets,delta=regions(home,movie,empty,keep,s)
    native=[];arms=[[] for _ in range(4)]
    for frame,masks,contrast in zip(movie,sets,delta,strict=True):
        plain,weighted=weighted_points(masks,contrast)
        native.append(plain)
        for arm,positions in zip(arms,[weighted,*centers_from_color(frame,empty,masks,plain,weighted)],strict=True):
            arm.append(positions)
    transport=None
    if all(len(x)==len(native[0]) for x in native):
        indices=np.arange(len(native[0]))
        for left,right in zip(native[:-1],native[1:]):
            _,indices=linear_sum_assignment(cdist(left[indices],right,'sqeuclidean'))
        transport=np.argsort(indices)
    return native,arms,transport


@torch.inference_mode()
def one(root,p,ident):
    torch.set_num_threads(1)
    dest=root/f'{ident}.npz'
    if dest.exists():
        return
    home=root.parent;source=home/'repaint-folded-teaching'
    archive=load_rows(source/str(p)/f'{ident}.pkl.gz')
    head,_=readers(home);c,k=divmod((ident-p*1000000)//1000,200)
    flags=np.ones((2,2,2,4,2),bool);queries=np.zeros((*flags.shape,3),int)
    quality=np.zeros((2,2,2,4,4),int)
    for g,q,t in np.ndindex(2,2,2):
        f=render(ident,c,k,4,settings(101+c,k,4,False),coatings(ident,c,k,False)[q],sign=t,
                 strength=.48,chain_arrangement=('open','folded')[g],early_rotation=True,fold_clearance=True)
        for s in (0,1):
            net,=trained(source,(1226-p,),s,'material')
            for w,clip in enumerate(f['movies']):
                r=archive[g,0,q,t,s,0,w];end=archive[g,0,q,t,s,1,w]
                native,arms,transport=observation(home,clip,f['empty'],window(f),s)
                pair=nearby_pairs(native[0])
                np.testing.assert_array_equal(pair,r['pair'])
                mask=forest(r['n'],pair,np.argsort(-net(torch.from_numpy(r['prior_x'])).numpy(),kind='stable'))
                fallback=None
                if transport is None:
                    scores=net(torch.from_numpy(end['prior_x'])).numpy()
                    fallback=result(end,end['frozen_join']&forest(end['n'],end['pair'],np.argsort(-scores,kind='stable')))[0]
                for i,series in enumerate(arms):
                    x=r['x'].copy()
                    x[:,1:9]=pair_features(series,0,pair,match_positions=native)[0][:,1:9]
                    predicted=head[s](torch.from_numpy(x)).numpy()>0
                    if i==0:
                        np.testing.assert_array_equal(x,r['x'])
                        np.testing.assert_array_equal(predicted,r['frozen_join'])
                    active=r['active_y']
                    quality[g,s,q,i]+=[(active==0).sum(),((active==0)&~predicted).sum(),
                                        (active==1).sum(),((active==1)&predicted).sum()]
                    initial,group=result(r,mask&predicted)
                    if transport is not None:
                        terminal=group[transport]
                        edges=np.transpose(np.triu_indices(end['n'],1))
                        last=result(dict(end,pair=edges),terminal[edges[:,0]]==terminal[edges[:,1]])[0]
                    else:
                        last=fallback
                    for d,m in enumerate((initial,last)):
                        flags[g,s,q,i,d]&=bool(m[0])
                        queries[g,s,q,i,d]+=m
    with np.load(home/'repaint-onset-ceiling'/str(p)/dest.name) as prev:
        np.testing.assert_array_equal(flags[...,0,:],prev['flags'][...,0,:])
        np.testing.assert_array_equal(queries[...,0,:,:],prev['queries'][...,0,:,:])
    tmp=dest.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,flags=flags,queries=queries,quality=quality)
    tmp.replace(dest)


def run(root):
    root.mkdir(exist_ok=True);home=root.parent
    source=home/'repaint-folded-teaching'
    swap=json.loads((source/'pose-swap-layouts.json').read_text())
    recent=json.loads((home/'repaint-folded-patch/layout-ids.json').read_text())
    selected={}
    for p in (612,614):
        paths=sorted(int(v.name.split('.')[0]) for v in (source/str(p)).glob('*.pkl.gz'))
        ids=[]
        for c in range(4):
            take=[v for v in paths if (v-p*1000000)//200000==c and (k:=(v//1000)%200)>1
                  and [c,k] not in swap[str(p)] and v not in recent[str(p)]]
            assert len(take)>=2
            ids+=take[:2]
        selected[p]=ids
    manifest=root/'layout-ids.json'
    raw=json.dumps(selected,indent=2)+'\n'
    if manifest.exists():
        assert manifest.read_text()==raw
    else:
        manifest.write_text(raw)
    banks={};gains=[];ok=True
    for p,ids in selected.items():
        with ProcessPoolExecutor(8) as pool:
            jobs=[pool.submit(one,root,p,i) for i in ids]
            for j in jobs:
                j.result()
        blocks={k:[] for k in ('flags','queries','quality')}
        for i in ids:
            with np.load(root/f'{i}.npz') as z:
                for k in blocks:
                    blocks[k].append(z[k])
        flags,queries,quality=(np.stack(v) for v in blocks.values())
        f=flags.all(-1);whole=f.sum(0);q=queries.sum((0,-2))
        gain=whole[...,1]-whole[...,0]
        delta=whole[1,:,1,1,None]-whole[1,:,1,:]
        gains.append(delta)
        ok &= bool((gain[1,:,1]>=1).all() and (gain>=-1).all() and (q[1,:,1,1,0]>q[1,:,1,0,0]).all())
        banks[p]=dict(complete=whole.tolist(),query_by_pose=queries.sum(0).tolist(),
                      labels=quality.sum(0).tolist(),rescued=(~f[...,0,None]&f).sum(0).tolist(),
                      lost=(f[...,0,None]&~f).sum(0).tolist())
    avg=np.mean(gains,axis=0)
    ok &= bool((avg[:,0]>=2).all() and (avg[:,2:]>=1).all())
    (root/'result.json').write_text(json.dumps(dict(qualified=ok,banks=banks,ids=selected,
       arms=['native_foreground','cap_color','position_permuted','central_third'],
       query=['exact','count','queries'],labels=['split','split_correct','join','join_correct']),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    run(p.parse_args().root)
