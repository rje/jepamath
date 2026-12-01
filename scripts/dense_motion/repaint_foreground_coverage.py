"""Locate the center of an ordinary moving region from its estimated foreground coverage."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache,partial
import json
from pathlib import Path

import numpy as np
import torch
from jepatrain.data import downsample
from dense_motion.connector_coat_data import painted_owners
from dense_motion.group_consistency import correct
from dense_motion.initial_scale_confirmation import choose,multiscale
from dense_motion.motion_evidence_held import changed_masks,locations,window
from dense_motion.native_forecast_groups import pair_features
from dense_motion.native_marker_recovery import geometry,readers
from dense_motion.native_motion_forecast import setup
from dense_motion.native_strong_separation import paired_rows
from dense_motion.repaint_motion_resolution import OFFSETS
from dense_motion.repaint_scale_displacement import owners
from dense_motion.repaint_student_score import students
from dense_motion.sideways_contact_transfer import coatings,render,settings
from dense_motion.three_cap_assembly import Reject
from dense_motion.two_weak_probes import components

ARMS=('native','enlarged','shuffled','weighted')


@lru_cache(maxsize=1024)
def permutation(size):
    return np.random.default_rng([20261201,size]).permutation(size)


def center_estimates(masks,contrast,enlarged):
    arms=[[],[],[],[]]
    for m in masks:
        pixels=np.argwhere(m)
        base=pixels.mean(0)
        sub=(2*pixels[:,None]+OFFSETS).reshape(-1,2)
        support=sub[enlarged[tuple(sub.T)]]
        intensity=contrast[tuple(pixels.T)]
        reference=np.quantile(intensity,.90)
        weight=np.minimum(intensity/reference,1.) if reference>0 else np.zeros_like(intensity)
        arms[0].append(base)
        arms[1].append((support.mean(0)+.5)/2-.5 if len(support) else base)
        for a,w in ((2,weight[permutation(len(weight))]),(3,weight)):
            arms[a].append(np.average(pixels,axis=0,weights=w) if w.sum()>0 else base)
    return [np.asarray(arm).reshape(-1,2) for arm in arms]


@torch.inference_mode()
def scene(root,panel,c,k):
    torch.set_num_threads(1)
    home=root.parent;ident=panel*1000000+c*200000+k*1000
    dest=root/str(panel)/f'{ident}.npz'
    if dest.exists() or dest.with_suffix('.rejected').exists():return
    teaching=panel in (509,511)
    ref=paired_rows(home,panel,ident) if teaching else None
    if teaching and ref is None:
        dest.with_suffix('.rejected').write_text('Original filmed benchmark unverified')
        return
    n=3+(k//4+c)%2
    paint,coats=settings(101+c,k,n,not teaching),coatings(ident,c,k,not teaching)
    detectors,limits=setup(home);heads,cuts=readers(home);parts=students(home/'native-repaint-student')
    flags=np.ones((2,2,2,4),bool);stats=np.zeros((*flags.shape,3));den=np.zeros(flags.shape[:-1],int)
    relations=None
    try:
        for a,q,t in np.ndindex(2,2,2):
            renderer=partial(render,sign=t,strength=(.48,.96)[a],early_rotation=True)
            film=renderer(ident,c,k,n,paint,coats[q])
            truth=owners(film)
            if truth is None:truth=painted_owners(film,ident,c,k,paint,coats[q],renderer)
            if (truth<0).any():raise Reject('Unverified filmed memberships')
            rel=truth[...,None]==truth[...,None,:]
            if relations is None:relations=rel
            np.testing.assert_array_equal(relations,rel);np.testing.assert_array_equal(rel[0],rel[1])
            raw=film['movies'].reshape(-1,128,128,3)
            contrast=np.abs(raw.astype(np.int16)-film['empty']).max(-1).reshape(-1,5,128,128)
            enlarged=(np.abs(downsample(raw,256).astype(np.int16)-downsample(film['empty'][None],256)).max(-1)>10).reshape(-1,5,256,256)
            tensor=torch.from_numpy(raw);keep=window(film)
            for s,(selector,cut,_) in enumerate(detectors):
                use,_=choose(selector,cut,tensor[0],film['empty'],keep,s,limits)
                net=parts[s][0];heat=multiscale(net,tensor) if use else net(tensor)[:,0].sigmoid().numpy()
                for w,clip in enumerate(film['movies']):
                    masks=[changed_masks(im,film['empty'],keep,locations(h,keep,'centroid',cut))
                           for im,h in zip(clip,heat[5*w:5*w+5],strict=True)]
                    positions=list(zip(*(center_estimates(m,contrast[w,f],enlarged[w,f]) for f,m in enumerate(masks)),strict=True))
                    base=positions[0]
                    for d in (0,1):
                        f=4*d;row=geometry(masks[f],base[f],film['track_masks'][w,f],truth[d,w])
                        pairs=row['pair'];x=pair_features(base,d,pairs)[0];two=len(set(truth[d,w]))==2
                        den[a,s,q]+=two
                        if ref is not None:
                            actual=ref[a][s,q,t,d,w]['tr']
                            np.testing.assert_array_equal(actual[:,None]==actual,rel[d,w])
                        for j,p in enumerate(positions):
                            take=x.copy()
                            if j:take[:,1:9]=pair_features(p,d,pairs,match_positions=base)[0][:,1:9]
                            edge=heads[s](torch.from_numpy(take)).numpy()>(cuts[s] if a else 0.)
                            hit=correct(row,edge);flags[a,s,q,j]&=hit
                            if two:
                                count=components(row['n'],pairs[edge])[0]
                                stats[a,s,q,j]+=[count==2,hit,count-2]
    except Reject as exc:
        if teaching:raise
        dest.with_suffix('.rejected').write_text(str(exc));return
    if teaching:
        with np.load(home/'native-repaint-student'/f'{panel}-layouts.npz') as z:
            np.testing.assert_array_equal(flags[...,0],z['flags'][c*24+k,:,:,:,1,0])
        control=home/'repaint-resolution-cutoff'/str(panel)/dest.name
        if control.exists():
            with np.load(control) as z:np.testing.assert_array_equal(flags[...,:2],z['flags'][...,:2])
    np.savez_compressed(dest,flags=flags,rates=stats/den[...,None,None])


def study(root,panel):
    ranks=16 if panel==596 else 24;folder=root/str(panel);folder.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(12) as pool:
        jobs=[pool.submit(scene,root,panel,c,k) for c,k in np.ndindex(4,ranks)]
        for j in jobs:j.result()
    flags=[];rates=[]
    for c,k in np.ndindex(4,ranks):
        path=folder/f'{panel*1000000+c*200000+k*1000}.npz'
        if path.exists():
            with np.load(path) as z:
                flags.append(z['flags']);rates.append(z['rates'])
            if panel!=596:
                with np.load(root.parent/'repaint-resolution-cutoff'/str(panel)/path.name) as z:
                    np.testing.assert_array_equal(flags[-1][...,:2],z['flags'][...,:2])
        else:
            assert path.with_suffix('.rejected').exists();flags.append(np.zeros((2,2,2,4),bool))
    flags=np.stack(flags).astype(int);complete=flags.sum(0)
    out=dict(verified=len(rates),arms=ARMS,complete=complete.tolist(),rates=np.mean(rates,axis=0).tolist(),contrasts={})
    idx=np.random.default_rng(panel).integers(len(flags),size=(10000,len(flags)))
    for j in range(3):
        delta=flags[...,3]-flags[...,j]
        lo,hi=np.quantile(delta[idx].sum(1),[.025,.975],axis=0)
        out['contrasts'][ARMS[j]]=dict(gain=delta.sum(0).tolist(),lower=lo.tolist(),upper=hi.tolist())
    (root/f'{panel}.json').write_text(json.dumps(out,indent=2)+'\n')
    return out


def screen(root):
    scores=[study(root,p) for p in (509,511)]
    ok=all(v['verified']>=90 and (np.asarray(v['complete'])[...,3]>=72).all() for v in scores)
    for arm in ARMS[:3]:
        diff=np.stack([v['contrasts'][arm]['gain'] for v in scores])
        gain=diff[:,0,:,1]
        ok &= (gain.mean(0)>=(6 if arm=='native' else 4)).all()
        ok &= (gain>0).all() if arm=='native' else (gain>=0).all()
        if arm=='native':ok &= (diff[:,1]>=-2).all()
    (root/'training.json').write_text(json.dumps({'qualifies':bool(ok)})+'\n')
    if ok:
        outcome=study(root,596)
        valid=outcome['verified']>=61 and (np.array(outcome['complete'])[...,3]>=48).all()
        for arm in ARMS[:3]:
            comp=outcome['contrasts'][arm];gain=np.array(comp['gain'])
            valid &= (gain[0,:,1]>=(6 if arm=='native' else 4)).all() and (np.array(comp['lower'])[0,:,1]>0).all()
            if arm=='native':valid &= (gain[1]>=-2).all()
        outcome['qualifies']=bool(valid)
        (root/'596.json').write_text(json.dumps(outcome,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('root',type=Path)
    screen(parser.parse_args().root)
