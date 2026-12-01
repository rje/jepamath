"""Read immutable possible connections through the three poses before separation."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch

from dense_motion.group_consistency import correct
from dense_motion.motion_evidence_held import window
from dense_motion.native_marker_recovery import nearby_pairs
from dense_motion.native_forecast_groups import pair_features
from dense_motion.repaint_corridor_evidence import evidence
from dense_motion.repaint_extra_links import forest
from dense_motion.repaint_filmed_neighbors import features
from dense_motion.repaint_folded_predict import observe
from dense_motion.repaint_folded_transfer import load_rows,trained
from dense_motion.sideways_contact_transfer import coatings,render,settings


def prior_inputs(positions,delta):
    pairs=nearby_pairs(positions)
    lengths,color=evidence(positions,pairs,delta)
    spatial=features(dict(pair=pairs,x=lengths.astype('f')[:,None]))
    return pairs,np.column_stack((spatial,color[:,:2]/255)).astype('f')


def observations(positions,delta,net,*,swap=False):
    frames=[]
    maps=[]
    first_x={}
    stable=all(len(x)==len(positions[0]) for x in positions)
    current=np.arange(len(positions[0]))
    for i,(pos,contrast) in enumerate(zip(positions,delta,strict=True)):
        if stable and i:
            cost=((positions[i-1][current][:,None]-pos[None,:])**2).sum(-1)
            _,current=linear_sum_assignment(cost)
        pairs,x=prior_inputs(pos,contrast)
        logit=net(torch.from_numpy(x)).numpy()
        frames.append((pairs,x,logit))
        if stable:
            ids=np.argsort(current)[pairs]
            keys=[tuple(sorted(v)) for v in ids]
            maps.append(dict(zip(keys,logit,strict=True)))
            if i==0 and swap:
                first_x=dict(zip(keys,x,strict=True))
    for d,i in enumerate((0,4)):
        pairs,frame_x,_=frames[i]
        # The frozen prior uses the third pose as the motion reference on stable tracks.
        # Reproduce its canonical baseline; the transported arms use pose-local lengths.
        geometry=features(dict(pair=pairs,x=pair_features(positions,d,pairs)[0]))
        x=np.column_stack((geometry,frame_x[:,7:]))
        ordinary=net(torch.from_numpy(x)).numpy()
        first,pooled=ordinary.copy(),ordinary.copy()
        first_geometry=x.copy();first_color=x.copy()
        used=np.zeros(len(pairs),bool)
        if stable:
            ids=list(maps[i])
            for j,key in enumerate(ids):
                if all(key in view for view in maps[:3]):
                    vals=[view[key] for view in maps[:3]]
                    used[j]=True;first[j]=vals[0];pooled[j]=np.mean(vals)
                    if swap:
                        first_geometry[j,:7]=first_x[key][:7]
                        first_color[j,7:]=first_x[key][7:]
        scores=(ordinary,first,pooled)
        if swap:
            scores=(ordinary,net(torch.from_numpy(first_geometry)).numpy(),net(torch.from_numpy(first_color)).numpy(),first)
        yield d,pairs,x,scores,used


@torch.inference_mode()
def one(root,p,c,k,*,swap=False):
    torch.set_num_threads(1)
    home=root.parent;ident=p*1000000+c*200000+k*1000
    file=root/str(p)/f'{ident}.pkl.gz'
    rows=load_rows(file)
    n_arms=4 if swap else 3
    flags=np.ones((2,2,2,n_arms),bool)
    coverage=np.zeros((2,2,2,2),int)
    metric=np.zeros((2,2,2,n_arms,2),int)
    endpoints=np.zeros((2,2,2,2,n_arms,2),int)
    bank=(614 if p==612 else 612,)
    for g,q,t in np.ndindex(2,2,2):
        film=render(ident,c,k,4,settings(101+c,k,4,False),coatings(ident,c,k,False)[q],
                    sign=t,strength=.48,early_rotation=True,chain_arrangement=('open','folded')[g],fold_clearance=True)
        for s in (0,1):
            net,=trained(root,bank,s,'material')
            for w,clip in enumerate(film['movies']):
                pos,_,delta=observe(home,clip,film['empty'],window(film),s)
                for d,pairs,x,scores,used in observations(pos,delta,net,swap=swap):
                    row=rows[g,0,q,t,s,d,w]
                    np.testing.assert_array_equal(pairs,row['pair'])
                    np.testing.assert_array_equal(x,row['prior_x'])
                    reference=net(torch.from_numpy(row['prior_x'])).numpy()
                    np.testing.assert_array_equal(scores[0],reference)
                    coverage[g,s,q]+=[used.sum(),len(used)]
                    for j,v in enumerate(scores):
                        mask=forest(row['n'],pairs,np.argsort(-v,kind='stable'))
                        hit=correct(row,mask & row['frozen_join'])
                        flags[g,s,q,j]&=hit
                        metric[g,s,q,j]+=[hit,1]
                        endpoints[g,s,q,d,j]+=[hit,1]
    return (flags,coverage,metric,endpoints) if swap else (flags,coverage,metric)


def pilot(root):
    result={};ok=True
    for p in (612,614):
        with ProcessPoolExecutor(8) as pool:
            jobs=[pool.submit(one,root,p,c,k) for c,k in np.ndindex(4,2)]
            flags,cov,hits=map(np.stack,zip(*(j.result() for j in jobs)))
        score=flags.sum(0);counts=cov.sum(0)
        fraction=counts[...,0]/counts[...,1].clip(1)
        change=score[...,2]-score[...,0]
        success=((fraction[1,:,0]>=.90).all() and (change[0]>=-1).all()
                 and (change[1,:,1]>=-1).all() and (change[1,:,0]>=2).all()
                 and (score[1,:,0,2]>=score[1,:,0,1]).all())
        ok&=bool(success)
        result[p]=dict(verified=len(flags),complete=score.tolist(),covered=fraction.tolist(),
                       queries=hits.sum(0).tolist(),qualifies=bool(success))
    (root/'early-views-pilot.json').write_text(json.dumps(dict(qualifies=ok,banks=result,
            arms=['endpoint','transported_first','first_three']),indent=2)+'\n')


def attribution(root):
    selected={}
    for p in (612,614):
        selected[p]=[]
        for c in range(4):
            available=[k for k in range(2,16) if (root/str(p)/f'{p*1000000+c*200000+k*1000}.pkl.gz').exists()]
            assert len(available)>=2
            selected[p].extend([(c,k) for k in available[:2]])
    manifest=root/'pose-swap-layouts.json'
    encoded=json.dumps(selected,indent=2)+'\n'
    if manifest.exists():
        assert manifest.read_text()==encoded
    else:
        manifest.write_text(encoded)
    banks={};qual=np.ones(3,bool);explain=np.ones(2,bool)
    for p,layouts in selected.items():
        with ProcessPoolExecutor(8) as pool:
            jobs=[pool.submit(one,root,p,c,k,swap=True) for c,k in layouts]
            flags,cov,hits,endpoints=map(np.stack,zip(*(j.result() for j in jobs)))
        score=flags.sum(0);counts=cov.sum(0);query=hits.sum(0)
        coverage=counts[...,0]/counts[...,1].clip(1)
        acc=query[...,0]/query[...,1].clip(1)
        gain=score[...,1:]-score[...,:1]
        delta=acc[...,1:]-acc[...,:1]
        for j in range(3):
            qual[j]&=((coverage[1,:,0]>=.90).all() and (gain[1,:,0,j]>=2).all()
                      and (gain[0,...,j]>=-1).all() and (gain[1,:,1,j]>=-1).all()
                      and (delta[1,:,0,j]>=.02).all())
        for j in range(2):
            explain[j]&=((score[1,:,0,j+1]>=score[1,:,0,3]-1).all() and
                         (acc[1,:,0,j+1]>=acc[1,:,0,3]-.02).all())
        banks[p]=dict(complete=score.tolist(),coverage=coverage.tolist(),queries=query.tolist(),
                      endpoints=endpoints.sum(0).tolist(),per_layout_queries=hits.tolist())
    (root/'pose-swap.json').write_text(json.dumps(dict(banks=banks, qualifies=qual.tolist(),
         single_component_qualified=(explain&qual[:2]).tolist(),arms=['endpoint','first_geometry','first_material','both_first']),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--attribute',action='store_true')
    a=p.parse_args()
    (attribution if a.attribute else pilot)(a.root)
