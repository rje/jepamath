"""Predict rigid pair motion from three earlier frames of one constant-area clip."""
import argparse,json,itertools
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from dense_motion.constant_movie_area import InvalidMovie, layout
from dense_motion.sideways_contact_transfer import render
from dense_motion.three_cap_assembly import Reject


def spin_forecast(points,pairs):
    early,late=points[:,:,0],points[:,:,2]
    early=early-early.mean(axis=2,keepdims=True)
    late=late-late.mean(axis=2,keepdims=True)
    dot=(early*late).sum((2,3))
    cross=(early[...,0]*late[...,1]-early[...,1]*late[...,0]).sum(2)
    angle=np.arctan2(cross,dot)
    rel=points[:,:,:,pairs[:,0]]-points[:,:,:,pairs[:,1]]
    initial=rel[:,:,2]
    errors=[]
    for frame,frac in ((3,.5),(4,1.)):
        c=np.cos(frac*angle)[:,:,None];s=np.sin(frac*angle)[:,:,None]
        expected=np.stack((c*initial[...,0]-s*initial[...,1],s*initial[...,0]+c*initial[...,1]),-1)
        errors.append(np.linalg.norm(rel[:,:,frame]-expected,axis=-1))
    distance=np.linalg.norm(rel,axis=-1)
    return np.maximum(*errors),np.abs(distance[:,:,3:]-distance[:,:,2:3]).max(2)


def rank(scores,truth,pairs):
    rows=[]
    for t in range(2):
        for k,(a,b) in enumerate(pairs):
            joined=truth[:,a]==truth[:,b]
            if not joined.any() or joined.all():continue
            diff=scores[t,~joined,k,None]-scores[t,joined,k][None,:]
            rows.append((diff>0).mean()+.5*(diff==0).mean())
    return np.mean(rows)


def scene(root,panel,cell,rank_id):
    def matched(*args,**kwargs):
        early=render(*args,**kwargs,early_rotation=True)
        if len(args)==6 and not kwargs.get('edit',False):
            original=render(*args,**kwargs)
            np.testing.assert_array_equal(early['movies'][:,[0,-1]],original['movies'][:,[0,-1]])
        return early
    try:
        val,early,truth,start=layout(root.parent,panel,cell,rank_id,observations=True,renderer=matched,independent_witness=True)
        old=root.parent/'single-movie-identifiability'/str(panel)/f'{cell}-{rank_id}.npz'
        if panel in (509,511):
            with np.load(old) as ref:
                original=ref['tracks']/2
                ref_truth=ref['membership']
        else:
            check,original,ref_truth,old_start=layout(root.parent,panel,cell,rank_id,observations=True)
            assert old_start==start and check['swapped_frames']==0
        np.testing.assert_array_equal(truth[:,:,None]==truth[:,None,:],ref_truth[:,:,None]==ref_truth[:,None,:])
        np.testing.assert_array_equal(early[:,:,[0,-1]],original[:,:,[0,-1]])
        pairs=np.array(list(itertools.combinations(range(truth.shape[1]),2)))
        signal,distance=spin_forecast(early,pairs)
        previous,_=spin_forecast(original,pairs)
        return dict(cell=cell,rank=rank_id,parts=truth.shape[1],swaps=val['swapped_frames'],
                    measures=[rank(s,truth,pairs) for s in (signal,previous,distance)])
    except (InvalidMovie,Reject) as e:
        return dict(cell=cell,rank=rank_id,rejected=str(e))


def evaluate(root,panel,pool):
    ranks=24 if panel in (509,511) else 16
    futures=[pool.submit(scene,root,panel,c,r) for c in range(4) for r in range(ranks)]
    rows=[f.result() for f in futures]
    valid=[r for r in rows if 'measures' in r]
    gate=len(valid)>=(90 if ranks==24 else 61) and not any(r['swaps'] for r in valid)
    by_n={}
    for n in (3,4):
        x=np.array([r['measures'] for r in valid if r['parts']==n])
        if not len(x):gate=False;continue
        diff=x[:,0,None]-x[:,1:]
        bs=np.random.default_rng([540,panel,n]).integers(len(x),size=(10000,len(x)))
        bounds=np.quantile(diff[bs].mean(1),[.025,.975],axis=0).T
        means=x.mean(0);gains=diff.mean(0)
        gate &= means[0]>=.80 and gains[0]>=.10 and gains[1]>=.05 and np.all(bounds[:,0]>0)
        by_n[n]=dict(layouts=len(x),mean=means.tolist(),gains=gains.tolist(),intervals=bounds.tolist())
    result=dict(panel=panel,verified=len(valid),order=['early_rotation','original_schedule','early_distance'],
                by_parts=by_n,swaps=sum(r['swaps'] for r in valid),qualifies=bool(gate),rows=rows)
    (root/f'{panel}.json').write_text(json.dumps(result,indent=2)+'\n')
    return bool(gate)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);args=p.parse_args()
    with ProcessPoolExecutor(10) as pool:
        gates=[evaluate(args.root,panel,pool) for panel in (509,511)]
        if all(gates):evaluate(args.root,540,pool)
