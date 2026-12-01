"""Test cutoff transfer and independently confirm a qualified size/motion curriculum."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache,partial
import gzip
import json
from pathlib import Path
import pickle

import numpy as np
import torch
from dense_motion.connector_coat_data import painted_owners
from dense_motion.group_consistency import correct
from dense_motion.initial_scale_confirmation import choose as choose_scale,multiscale
from dense_motion.motion_evidence_held import changed_masks,locations,window
from dense_motion.native_forecast_groups import pair_features
from dense_motion.native_marker_recovery import geometry,readers
from dense_motion.native_motion_forecast import setup
from dense_motion.native_motion_student import model
from dense_motion.repaint_factorial_teaching import ARMS
from dense_motion.repaint_scale_displacement import owners
from dense_motion.repaint_shared_cutoff import GRID,choose
from dense_motion.repaint_split_ranking import weighted_points
from dense_motion.repaint_student_score import students
from dense_motion.sideways_contact_transfer import coatings,render,settings
from dense_motion.three_cap_assembly import Reject


@lru_cache(maxsize=1)
def heads(root):
    return [[model(root/'results'/f'{s}-{name}.pt') for name in ARMS] for s in (0,1)]


def fresh_rows(home,ident,c,k):
    paint_count=3+(k//4+c)%2;paint=settings(101+c,k,paint_count,True)
    coats=coatings(ident,c,k,True);parts=students(home/'native-repaint-student')
    detectors,limits=setup(home);original,cuts=readers(home);rows={};relation=None
    for a,q,t in np.ndindex(2,2,2):
        renderer=partial(render,sign=t,strength=(.48,.96)[a],early_rotation=True)
        film=renderer(ident,c,k,paint_count,paint,coats[q])
        truth=owners(film)
        if truth is None:truth=painted_owners(film,ident,c,k,paint,coats[q],renderer)
        if (truth<0).any():raise Reject('Unverified removed object')
        both=truth[...,None]==truth[...,None,:]
        np.testing.assert_array_equal(both[0],both[1])
        if relation is None:relation=both
        np.testing.assert_array_equal(relation,both)
        keep=window(film);movies=film['movies'];frames=torch.from_numpy(movies.reshape(-1,128,128,3))
        diff=np.abs(movies.astype(np.int16)-film['empty']).max(-1)
        for s,(selector,cut,_) in enumerate(detectors):
            scaled,_=choose_scale(selector,cut,frames[0],film['empty'],keep,s,limits)
            net=parts[s][0];heat=multiscale(net,frames) if scaled else net(frames)[:,0].sigmoid().numpy()
            for w,clip in enumerate(movies):
                masks=[changed_masks(im,film['empty'],keep,locations(h,keep,'centroid',cut))
                       for im,h in zip(clip,heat[5*w:5*w+5],strict=True)]
                base,p=zip(*(weighted_points(group,delta) for group,delta in zip(masks,diff[w],strict=True)))
                for d in (0,1):
                    f=4*d;row=geometry(masks[f],base[f],film['track_masks'][w,f],truth[d,w])
                    x=pair_features(base,d,row['pair'])[0]
                    x[:,1:9]=pair_features(p,d,row['pair'],match_positions=base)[0][:,1:9]
                    row['x']=x;row['logits']=[None,original[s](torch.from_numpy(x)).numpy()-(cuts[s] if a else 0.)]
                    rows[a,q,t,s,d,w]=row
    return rows


@torch.inference_mode()
def one(root,panel,c,k):
    torch.set_num_threads(1)
    home=root.parent;ident=panel*1000000+c*200000+k*1000
    if panel==598:
        try:rows=fresh_rows(home,ident,c,k)
        except Reject:return None
    else:
        path=home/'repaint-split-ranking'/str(panel)/f'{ident}.pkl.gz'
        with gzip.open(path,'rb') as f:rows=pickle.load(f)
    flags=np.ones((2,2,2,2,len(GRID)),bool);baseline=np.ones((2,2,2),bool)
    for (a,q,t,s,d,w),row in rows.items():
        baseline[a,s,q]&=correct(row,row['logits'][1]>0)
        x=torch.from_numpy(row['x'])
        for j,net in enumerate(heads(root)[s]):
            take=np.flatnonzero(flags[a,s,q,j])
            if len(take):
                patterns,index=np.unique(net(x).numpy()>GRID[take,None],axis=0,return_inverse=True)
                flags[a,s,q,j,take]=np.array([correct(row,p) for p in patterns])[index]
    if panel!=598:
        with np.load(home/'repaint-foreground-coverage'/str(panel)/f'{ident}.npz') as z:
            np.testing.assert_array_equal(baseline,z['flags'][...,3])
    return flags,baseline


def bank(root,panel):
    ranks=16 if panel==598 else 24
    with ProcessPoolExecutor(10) as pool:
        jobs=[pool.submit(one,root,panel,c,k) for c,k in np.ndindex(4,ranks)]
        results=[j.result() for j in jobs]
    valid=np.array([v is not None for v in results])
    flags=np.zeros((4*ranks,2,2,2,2,len(GRID)),bool)
    baseline=np.zeros((4*ranks,2,2,2),bool)
    for i in np.flatnonzero(valid):flags[i],baseline[i]=results[i]
    np.savez_compressed(root/f'grid-{panel}.npz',flags=flags,baseline=baseline,valid=valid)
    return flags,baseline,valid


def select(grid,choices):
    selected=np.empty(grid.shape[:-1],bool)
    for s,a in np.ndindex(2,2):selected[:,:,s,:,a]=grid[:,:,s,:,a,choices[s,a]]
    return selected


def choose_all(grid):
    return np.array([[choose(grid[:,:,s,:,a].sum(0)) for a in (0,1)] for s in (0,1)])


def screen(root):
    panels=(509,511);banks=[bank(root,p) for p in panels]
    pooled=choose_all(np.concatenate([v[0] for v in banks]))
    ok=True;gains=[];out=dict(pooled=GRID[pooled].tolist(),panels={})
    for i,p in enumerate(panels):
        grid,baseline,valid=banks[i];choices=choose_all(banks[1-i][0])
        total=select(grid,choices).sum(0);base=baseline.sum(0)
        versus=np.stack([total[...,1]-v for v in (base,total[...,0])],axis=-1)
        ok &= bool(valid.sum()>=90 and (total[...,1]>=72).all() and (versus[1,:,:,0]>=-2).all() and (versus[0,:,1]>=0).all())
        gains.append(versus[0,:,1])
        out['panels'][p]=dict(cuts=GRID[choices].tolist(),total=total.tolist(),base=base.tolist(),gains=versus.tolist())
    out['qualifies']=bool(ok and (np.mean(gains,axis=0)>=4).all())
    (root/'training.json').write_text(json.dumps(out,indent=2)+'\n')


def confirm(root):
    stage=json.loads((root/'training.json').read_text());assert stage['qualifies']
    choices=np.searchsorted(GRID,stage['pooled']);grid,base,valid=bank(root,598)
    result=select(grid,choices);total=result.sum(0);ok=valid.sum()>=61 and (total[...,1]>=48).all()
    out=dict(verified=int(valid.sum()),complete=total.tolist(),baseline=base.sum(0).tolist(),contrasts={})
    idx=np.random.default_rng(598).integers(len(grid),size=(10000,len(grid)))
    for name,other in [('frozen',base),('coupled',result[...,0])]:
        diff=result[...,1].astype(int)-other;gain=diff.sum(0)
        lo,hi=np.quantile(diff[idx].sum(1),[.025,.975],axis=0)
        ok &= (gain[0,:,1]>=4).all() and (lo[0,:,1]>0).all()
        if name=='frozen':ok &= (gain[1]>=-2).all()
        out['contrasts'][name]=dict(gain=gain.tolist(),lower=lo.tolist(),upper=hi.tolist())
    out['qualifies']=bool(ok)
    (root/'598.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('root',type=Path);parser.add_argument('--confirm',action='store_true')
    args=parser.parse_args()
    (confirm if args.confirm else screen)(args.root)
