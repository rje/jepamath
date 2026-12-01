"""Exchange static spacing and observed motion between matched scales during evaluation."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path

import numpy as np
import torch
from dense_motion.connector_coat_data import painted_owners
from dense_motion.group_consistency import correct
from dense_motion.initial_scale_confirmation import choose,multiscale
from dense_motion.motion_evidence_held import changed_masks,locations,window
from dense_motion.native_forecast_groups import pair_features
from dense_motion.native_marker_recovery import geometry,readers
from dense_motion.native_motion_forecast import setup
from dense_motion.repaint_scale_displacement import SIZES,owners
from dense_motion.repaint_student_score import students
from dense_motion.repaint_track_audit import physical_order,switches
from dense_motion.sideways_contact_transfer import coatings,render,settings
from dense_motion.two_weak_probes import components

ARMS=('original','donor_distance','donor_motion','donor_both')


def observations(film,truth,s,threshold,net,selector,limits):
    frames=torch.from_numpy(film['movies'].reshape(-1,128,128,3));keep=window(film)
    use,_=choose(selector,threshold,frames[0],film['empty'],keep,s,limits)
    heat=multiscale(net,frames) if use else net(frames)[:,0].sigmoid().numpy()
    records=[]
    for w,clip in enumerate(film['movies']):
        caps=film['track_masks'][w]
        masks=[changed_masks(im,film['empty'],keep,locations(h,keep,'centroid',threshold))
               for im,h in zip(clip,heat[5*w:5*w+5])]
        pos=[np.array([np.argwhere(m).mean(0) for m in group]).reshape(-1,2) for group in masks]
        orders=[physical_order(ms,cs) for ms,cs in zip(masks,caps)]
        eligible=all(o is not None for o in orders) and not switches(pos,orders)
        rows=[geometry(masks[d*4],pos[d*4],caps[d*4],truth[d,w]) for d in (0,1)]
        records.append((rows,pos,orders,eligible))
    return records


@torch.inference_mode()
def scene(root,panel,c,k):
    ident=panel*1000000+c*200000+k*1000;name=f'{ident}.npz'
    home=root.parent;folder=root/str(panel);folder.mkdir(exist_ok=True);dest=folder/name
    if dest.exists():return
    ref=home/'repaint-scale-displacement'/str(panel)/name
    if not ref.exists():
        assert ref.with_suffix('.rejected').exists();return
    flags=np.ones((2,2,2,2,4),bool)
    stats=np.zeros((2,2,2,2,4,3));number=np.zeros((2,2,2,2),int);mapped=np.zeros_like(number)
    held=panel==586;n=3+(k//4+c)%2;paint=settings(101+c,k,n,held);coats=coatings(ident,c,k,held)
    det,limits=setup(home);students_=students(home/'native-repaint-student');heads,_=readers(home)
    for q,t,j in np.ndindex(2,2,2):
        movies=[];truths=[]
        for i,size in enumerate(SIZES):
            coeff=.48 if i==j else .48*SIZES[j]/size
            renderer=partial(render,sign=t,strength=coeff,early_rotation=True,geometry_scale=size)
            film=renderer(ident,c,k,n,paint,coats[q]);truth=owners(film)
            if truth is None:truth=painted_owners(film,ident,c,k,paint,coats[q],renderer)
            assert (truth>=0).all()
            movies.append(film);truths.append(truth)
        np.testing.assert_array_equal(truths[0][...,None]==truths[0][:,:,None,:],
                                      truths[1][...,None]==truths[1][:,:,None,:])
        for s,(selector,cut,_) in enumerate(det):
            obs=[observations(film,truth,s,cut,students_[s][0],selector,limits) for film,truth in zip(movies,truths)]
            for i in (0,1):
                for one,other in zip(obs[i],obs[1-i]):
                    rows,pos,orders,eligible=one;_,donor,donor_order,usable=other
                    for d,row in enumerate(rows):
                        actual=len(set(row['tr']));pairs=row['pair'];x=pair_features(pos,d,pairs)[0]
                        take=eligible and usable
                        features=[x]
                        if take:
                            physical=np.argsort(orders[4*d])[pairs]
                            np.testing.assert_array_equal(orders[4*d][physical],pairs)
                            alt=pair_features(donor,d,donor_order[4*d][physical])[0]
                            assert (alt[:,-1]==1).all() and (x[:,-1]==1).all()
                            np.testing.assert_array_equal(alt[:,9:],x[:,9:])
                            for cols in (slice(0,1),slice(1,9),slice(0,9)):
                                z=x.copy();z[:,cols]=alt[:,cols];features.append(z)
                        else:features.extend([x]*3)
                        if actual==2:
                            number[i,j,s,q]+=1;mapped[i,j,s,q]+=take
                        for a,v in enumerate(features):
                            edge=heads[s](torch.from_numpy(v)).numpy()>0
                            right=correct(row,edge);flags[i,j,s,q,a]&=right
                            if actual==2:
                                num=components(row['n'],pairs[edge])[0]
                                stats[i,j,s,q,a]+=[num==2,right,num-2]
    rates=stats/number[...,None,None]
    with np.load(ref) as z:
        np.testing.assert_array_equal(flags[...,0],z['flags'][...,0])
        np.testing.assert_allclose(rates[...,0,:],z['rates'][...,:3])
    np.savez_compressed(dest,flags=flags,rates=rates,eligible=mapped/number)


def study(root,panel):
    ranks=16 if panel==586 else 2
    with ProcessPoolExecutor(12) as pool:
        jobs=[pool.submit(scene,root,panel,c,k) for c,k in np.ndindex(4,ranks)]
        for j in jobs:j.result()
    samples=[[],[],[]]
    for path in sorted((root/str(panel)).glob('*.npz')):
        with np.load(path) as z:
            for k,name in enumerate(('flags','rates','eligible')):samples[k].append(z[name])
    flags,rates,eligible=map(np.stack,samples);n=len(flags)
    original=json.loads((root.parent/'repaint-scale-displacement'/f'{panel}.json').read_text())
    np.testing.assert_equal(n,original['verified'])
    change=rates[...,1:,:]-rates[...,0:1,:]
    by_size=change.mean(2)
    mediated=(by_size[:,0]-by_size[:,1])/2
    idx=np.random.default_rng(panel).integers(n,size=(10000,n))
    # Summarize one metric at a time to bound bootstrap memory.
    cis=[np.quantile(mediated[...,i][idx].mean(1),[.025,.975],axis=0) for i in range(3)]
    low,high=np.stack(cis,axis=-1)
    mean=mediated.mean(0);coverage=eligible.mean((0,1,2));size_gain=np.array(original['contrasts']['geometry_main']['change'])[:,:,1]
    enough=bool((coverage[:,1]>=.9).all())
    qualifies=((mean[:,1,:,1]>=.5*size_gain[:,1,None])&(low[:,1,:,1]>0)).all(0)&enough
    report=dict(verified=n,order=ARMS,rate_metrics=['two_count','two_memberships','two_signed_error'],
                eligibility=eligible.mean(0).tolist(),mean_eligibility=coverage.tolist(),
                complete=flags.sum(0).tolist(),rates=rates.mean(0).tolist(),
                changes_by_recipient_size=by_size.mean(0).tolist(),symmetric_change=mean.tolist(),
                lower=low.tolist(),upper=high.tolist(),qualifies_source=qualifies.tolist())
    (root/f'{panel}.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args()
    study(a.root,509)
    study(a.root,586)
