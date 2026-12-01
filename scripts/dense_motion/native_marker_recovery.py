"""Recover native region markers from separated heatmap cores and persistent weak islands."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import center_of_mass, label
from scipy.spatial.distance import cdist, pdist
import torch

from dense_motion.constant_area_fit import PairReader
from dense_motion.group_consistency import correct
from dense_motion.initial_scale_confirmation import multiscale
from dense_motion.localized_probes import read
from dense_motion.motion_evidence_held import locations,changed_masks,window
from dense_motion.native_forecast_groups import pair_features,rows_for
from dense_motion.native_forecast_errors import category
from dense_motion.native_motion_forecast import setup
from dense_motion.native_strong_separation import gather
from dense_motion.passive_proposal_ceiling import outcome
from dense_motion.repaint_center_data import center
from dense_motion.sideways_contact_transfer import render,coatings,settings


def components(mask,heat):
    labels,n=label(mask,structure=np.ones((3,3),bool))
    ids=np.arange(1,n+1)
    return (labels,np.bincount(labels.ravel(),minlength=n+1)[1:],
            np.asarray(center_of_mass(heat,labels,ids)).reshape(-1,2) if n else np.empty((0,2)))


def markers(heat,keep,cut):
    labels,_,ordinary=components((heat>=cut)&keep,heat)
    core,size,centers=components((heat>=(1+cut)/2)&keep,heat)
    low,low_size,lower=components((heat>=.5)&keep,heat)
    retained=[];splits=0
    for j,original in enumerate(ordinary,1):
        inner=np.unique(core[labels==j]);inner=inner[inner>0]-1
        pts=centers[inner[size[inner]>=2]]
        if len(pts)>=2 and pdist(pts).min()>=4:
            retained.extend(pts);splits+=1
        else:retained.append(original)
    retained=np.asarray(retained).reshape(-1,2)
    overlaps=np.unique(low[labels>0])
    candidates=lower[(low_size>=2)&~np.isin(np.arange(1,len(lower)+1),overlaps)]
    if len(retained) and len(candidates):
        candidates=candidates[cdist(candidates,retained).min(1)>=4]
    return ordinary,retained,candidates,splits


def movie_markers(heat,keep,cut):
    obs=[markers(h,keep,cut) for h in heat]
    candidates=[np.concatenate([retained,low]) for _,retained,low,_ in obs]
    base=[];new=[];tally=Counter()
    for t,(marks,retained,low,splits) in enumerate(obs):
        supported=np.ones(len(low),bool)
        for j in (t-1,t+1):
            if 0<=j<len(obs) and len(low):
                supported &= (cdist(low,candidates[j]).min(1)<=4) if len(candidates[j]) else False
        base.append(marks)
        new.append(np.concatenate([retained,low[supported]]))
        tally['frames']+=1;tally['core_splits']+=splits;tally['lower_additions']+=int(supported.sum())
        tally['changed_frames']+=int(splits>0 or supported.any())
    return (base,new),tally


def nearby_pairs(centers):
    pairs = [(a,b) for a,b in combinations(range(len(centers)),2)
             if np.linalg.norm(centers[a]-centers[b])<=16.]
    return np.asarray(pairs, dtype=int).reshape(-1,2)


def geometry(masks,centers,caps,truth):
    n=len(masks)
    pairs=nearby_pairs(centers)
    y,x=np.array([center(cap) for cap in caps]).T
    anchors=np.where(masks[:,y,x],np.arange(n)[:,None],-1).max(0,initial=-1)
    return dict(n=n,pair=pairs,anchor=anchors,ov=(masks[:,None]&caps).sum((2,3)),area=caps.sum((1,2)),tr=truth)


@lru_cache(maxsize=1)
def readers(home):
    cut=json.loads((home/'native-strong-calibration/training.json').read_text())['pooled']
    nets=[]
    for s in (0,1):
        h=PairReader()
        h.load_state_dict(torch.load(home/'native-forecast-groups/results'/f'{s}-forecast.pt',
                                     map_location='cpu',weights_only=True))
        nets.append(h.eval())
    return nets,cut


@torch.inference_mode()
def scene(root,panel,c,k):
    home=root.parent;ident=panel*1000000+c*200000+k*1000
    f=home/f'native-strong-rotation-{panel}'/f'{ident}.pkl.gz'
    if not f.is_file():
        assert f.with_name(f'{ident}.rejected').is_file()
        return None
    rows=rows_for(f)
    if rows is None:return None
    blob=read(f)
    detectors,_=setup(home);nets,cuts=readers(home)
    n=3+(k//4+c)%2;reserved=panel==570
    paint=settings(101+c,k,n,reserved)
    reasons={key:set() for key in np.ndindex(2,2,2)}
    changes=Counter()
    for q,coat in enumerate(coatings(ident,c,k,reserved)):
        for turn in (0,1):
            film=render(ident,c,k,n,paint,coat,sign=turn,early_rotation=True,strength=.96)
            keep=window(film); frames=film['movies']
            tensor=torch.from_numpy(frames.reshape(-1,128,128,3))
            for s,(net,cut,_) in enumerate(detectors):
                heat=multiscale(net,tensor) if blob['scale_choices'][s,q][0] else net(tensor)[:,0].sigmoid().numpy()
                for w,clip in enumerate(frames):
                    hh=heat[5*w:5*w+5]
                    strategies,events=movie_markers(hh,keep,cut)
                    changes.update({f'{s}_{q}_{key}':v for key,v in events.items()})
                    for method,marks in enumerate(strategies):
                        ms=[changed_masks(im,film['empty'],keep,pt) for im,pt in zip(clip,marks)]
                        pos=[np.array([np.argwhere(m).mean(0) for m in masks]).reshape(-1,2) for masks in ms]
                        for end in (0,1):
                            frame=4*end;reference=rows[s,q,turn,end,w]
                            row=geometry(ms[frame],pos[frame],film['track_masks'][w,frame],reference['tr'])
                            x=pair_features(pos,end,row['pair'])[0]
                            if not method:
                                for key in ('n','pair','anchor','ov','area'):
                                    np.testing.assert_array_equal(row[key],reference[key])
                                np.testing.assert_allclose(x,reference['single_forecast'][0],atol=1e-6,rtol=1e-6)
                            edges=nets[s](torch.from_numpy(x)).numpy()>cuts[s]
                            reason='correct'
                            if not correct(row,edges):
                                reason=outcome(row)
                                if reason=='possible':
                                    reason='stable' if len(x) and x[0,-1] else 'missing'
                            reasons[method,s,q].add(reason)
    return {key:category(value) for key,value in reasons.items()},changes


def evaluate(root,panel,pool):
    n=64 if panel==570 else 96
    jobs=[pool.submit(scene,root,panel,c,k) for c in range(4) for k in range(n//4)]
    data=[task.result() for task in jobs]
    flags=np.zeros((n,2,2,2,2),bool)
    changes=Counter();errors={}
    for i,value in enumerate(data):
        if value is None:continue
        categories,tally=value;changes.update(tally)
        for key,reason in categories.items():
            flags[(i,*key)]=[reason=='correct',reason!='impossible']
            errors.setdefault('_'.join(map(str,key)),Counter())[reason]+=1
    if n==96:
        with np.load(root.parent/'native-strong-calibration'/f'{panel}-thresholds.npz') as ref:
            for s,cut in enumerate(readers(root.parent)[1]):
                j,=np.flatnonzero(ref['grid']==cut)
                np.testing.assert_array_equal(flags[:,0,s,:,0],ref['complete'][:,s,:,j])
    diff=flags[:,1].astype(int)-flags[:,0]
    idx=np.random.default_rng(panel).integers(n,size=(10000,n))
    low,high=np.quantile(diff[idx].sum(1),[.025,.975],axis=0)
    verified=sum(v is not None for v in data)
    gain=diff.sum(0);total=flags.sum(0)
    if n==96:
        gate=verified>=90 and (gain[:,1]>=3).all() and (gain[:,0,0]>=-2).all()
    else:
        gate=verified>=61 and (total[1,:,:,0]>=48).all() and (gain[:,1,0]>=3).all() and (low[:,1,0]>0).all()
    z=dict(verified=verified,layouts=n,axes=['marker','seed','paint','metric'],metrics=['complete','attainable'],
           totals=total.tolist(),gains=gain.tolist(),lower=low.tolist(),upper=high.tolist(),
           layouts_by_failure=errors,marker_changes=changes,qualifies=bool(gate))
    (root/f'{panel}.json').write_text(json.dumps(z,indent=2)+'\n')
    np.savez_compressed(root/f'{panel}-layouts.npz',flags=flags)
    return gate,diff


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path)
    a=p.parse_args()
    with ProcessPoolExecutor(12) as pool:
        results=[evaluate(a.root,n,pool) for n in (509,511)]
        changes=np.concatenate([value[:, :,1,0] for _,value in results])
        idx=np.random.default_rng(570).integers(len(changes),size=(10000,len(changes)))
        lower=np.quantile(changes[idx].sum(1),.025,axis=0)
        ready=all(ok for ok,_ in results) and (lower>0).all()
        (a.root/'training.json').write_text(json.dumps(dict(qualifies=bool(ready),pooled_lower=lower.tolist()))+'\n')
        if ready:
            jobs=[pool.submit(gather,a.root.parent,570,c,f,True) for c,f in np.ndindex(4,2)]
            for job in jobs:job.result()
            evaluate(a.root,570,pool)
