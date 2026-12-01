"""Evaluate four additional physical observations at unchanged weak displacement."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from dense_motion.expected_motion_groups import describe
from dense_motion.group_consistency import correct
from dense_motion.initial_scale_confirmation import multiscale
from dense_motion.localized_probes import read
from dense_motion.motion_evidence_held import changed_masks,locations,window
from dense_motion.native_forecast_groups import pair_features,rows_for,rotate
from dense_motion.native_marker_recovery import readers
from dense_motion.native_motion_forecast import setup
from dense_motion.repaint_student_score import students
from dense_motion.sideways_contact_transfer import coatings,settings,render


def regression(positions):
    n=len(positions[0])
    if n<2 or any(len(p)!=n for p in positions):
        return None
    tracks=[positions[0]]
    for p in positions[1:]:
        _,order=linear_sum_assignment(((tracks[-1][:,None]-p[None,:])**2).sum(-1))
        tracks.append(p[order])
    times=np.linspace(0,4,len(tracks))
    points=np.stack(tracks);points-=points.mean(1,keepdims=True)
    early=times<=2
    first=points[0];last=points[early]
    dots=(first*last).sum((1,2))
    cross=(first[:,0]*last[:,:,1]-first[:,1]*last[:,:,0]).sum(1)
    angle=np.unwrap(np.arctan2(cross,dots))
    speed=(angle@times[early])/(times[early]@times[early])
    local=rotate(points,-speed*times[:,None])
    design=np.stack((np.ones_like(times),np.maximum(times/2-1,0)),axis=1)
    coef=np.linalg.lstsq(design,local.reshape(len(times),-1),rcond=None)[0].reshape(2,n,2)
    t=np.arange(5)
    template=coef[0]+np.maximum(t/2-1,0)[:,None,None]*coef[1]
    predicted=rotate(template,speed*t[:,None])
    return predicted,np.argsort(order)


def inputs(fit,pairs,end):
    points,inverse=fit
    x=describe(points[None,None],inverse[pairs] if end else pairs)[0][0,0]
    x[:,-1]=1
    return x


@torch.inference_mode()
def scene(root,panel,c,k):
    home=root.parent;ident=panel*1000000+c*200000+k*1000
    filename=f'{ident}.pkl.gz'
    source=home/'repaint-weak-grouping'/str(panel)/filename
    if not source.exists():
        assert source.with_suffix('.rejected').exists()
        return None
    rows=rows_for(source);assert rows is not None
    choices=read(home/f'native-early-rotation-{panel}'/filename)['scale_choices']
    nets=students(home/'native-repaint-student');original,_=setup(home);heads,_=readers(home)
    n=3+(k//4+c)%2
    held=panel not in (509,511)
    paint=settings(101+c,k,n,held)
    flags=np.ones((2,2,3),bool);counts=np.zeros((2,2,3),int)
    for q,coat in enumerate(coatings(ident,c,k,held)):
        for turn in (0,1):
            opt=dict(sign=turn,strength=.48,early_rotation=True)
            base=render(ident,c,k,n,paint,coat,**opt)
            dense=render(ident,c,k,n,paint,coat,more_poses=True,**opt)
            for field in ('movies','track_masks'):
                np.testing.assert_array_equal(dense[field][:,::2],base[field])
            for field in ('departures','end_departures'):
                for x,y in zip(dense[field],base[field],strict=True):np.testing.assert_array_equal(x,y)
            keep=window(base);frames=torch.from_numpy(dense['movies'].reshape(-1,128,128,3))
            for s,(_,cut,_) in enumerate(original):
                net=nets[s][0]
                heat=multiscale(net,frames) if choices[s,q][0] else net(frames)[:,0].sigmoid().numpy()
                for w,clip in enumerate(dense['movies']):
                    masks=[changed_masks(im,base['empty'],keep,locations(h,keep,'centroid',cut))
                           for im,h in zip(clip,heat[9*w:9*w+9])]
                    pos=[np.array([np.argwhere(m).mean(0) for m in group]).reshape(-1,2) for group in masks]
                    five=regression(pos[::2]);nine=regression(pos) if five is not None else None
                    counts[s,q]+=[1,five is not None,nine is not None]
                    for d in (0,1):
                        row=rows[s,q,turn,d,w];pairs=row['pair'];x=row['single_forecast'][0]
                        np.testing.assert_allclose(pair_features(pos[::2],d,pairs)[0],x,rtol=1e-6,atol=1e-6)
                        features=[x]+[x if fit is None else inputs(fit,pairs,d) for fit in (five,nine)]
                        for a,inp in enumerate(features):
                            assert np.isfinite(inp).all()
                            flags[s,q,a]&=correct(row,heads[s](torch.from_numpy(inp)).numpy()>0)
    return flags,counts


def study(root,panel):
    n=96
    with ProcessPoolExecutor(10) as pool:
        jobs=[pool.submit(scene,root,panel,*divmod(i,n//4)) for i in range(n)]
        result=[j.result() for j in jobs]
    flags=np.stack([r[0] if r else np.zeros((2,2,3),bool) for r in result])
    with np.load(root.parent/'repaint-weak-grouping'/f'{panel}-layouts.npz') as z:
        np.testing.assert_array_equal(flags[...,0],z['flags'][...,0])
    diff=flags[...,2,None].astype(int)-flags[...,:2]
    idx=np.random.default_rng(panel).integers(n,size=(10000,n))
    lo,hi=np.quantile(diff[idx].sum(1),[.025,.975],axis=0)
    total=flags.sum(0);g=diff.sum(0)
    ok=bool((g[:,1]>=4).all() and (lo[:,1]>0).all() and (total[...,2]>=48).all() and (g[:,0,0]>=-2).all())
    z=dict(qualifies=ok,verified=sum(r is not None for r in result),complete=total.tolist(),gains=g.tolist(),
           lower=lo.tolist(),upper=hi.tolist(),movies_five_nine=sum(r[1] for r in result if r).tolist())
    np.savez_compressed(root/f'{panel}-layouts.npz',flags=flags)
    (root/f'{panel}.json').write_text(json.dumps(z,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path);p.add_argument('panel',type=int,choices=(509,511))
    a=p.parse_args()
    assert not json.loads((a.root.parent/'repaint-mixed-strength/training.json').read_text())['qualifies']
    study(a.root,a.panel)
