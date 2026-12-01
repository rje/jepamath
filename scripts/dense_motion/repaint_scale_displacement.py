"""Factor body scale and absolute release distance within each physical layout."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from dense_motion.connector_coat_data import painted_owners
from dense_motion.group_consistency import correct
from dense_motion.initial_scale_confirmation import choose,multiscale
from dense_motion.localized_probes import read
from dense_motion.motion_evidence_held import changed_masks,locations,window
from dense_motion.native_forecast_groups import pair_features
from dense_motion.native_marker_recovery import geometry,readers
from dense_motion.native_motion_forecast import setup
from dense_motion.passive_proposal_ceiling import outcome
from dense_motion.repaint_student_score import students
from dense_motion.sideways_contact_transfer import coatings,render,settings
from dense_motion.three_cap_assembly import Reject
from dense_motion.two_weak_probes import components

SIZES=(.85,1.15)
METRICS=('two_count','two_count_and_members','two_signed_error','all_signed_error','two_attainable')


def owners(film):
    values=[]
    for d,key in enumerate(('departures','end_departures')):
        worlds=[]
        for w,removed in enumerate(film[key]):
            masks=film['track_masks'][w,4*d];area=masks.sum((1,2))
            change=(np.abs(removed.astype(np.int16)-film['movies'][w,4*d]).max(-1)>10)
            frac=(masks[:,None]&change).sum((2,3))/area.clip(1)[:,None]
            gone=frac>=.90
            if (area<12).any() or (gone.sum(1)!=1).any() or ((~gone)&(frac>.10)).any():return None
            worlds.append(gone.argmax(1))
        values.append(worlds)
    return np.array(values)


@torch.inference_mode()
def measure(film,truth,home):
    detectors,limits=setup(home);heads,_=readers(home);fitted=students(home/'native-repaint-student')
    frames=torch.from_numpy(film['movies'].reshape(-1,128,128,3));keep=window(film)
    flags=np.ones((2,2),bool);totals=np.zeros((2,len(METRICS)));den=np.zeros((2,len(METRICS)))
    for s,(selector,cut,_) in enumerate(detectors):
        use,_=choose(selector,cut,frames[0],film['empty'],keep,s,limits)
        net=fitted[s][0];heat=multiscale(net,frames) if use else net(frames)[:,0].sigmoid().numpy()
        for w,clip in enumerate(film['movies']):
            masks=[changed_masks(im,film['empty'],keep,locations(h,keep,'centroid',cut)) for im,h in zip(clip,heat[5*w:5*w+5])]
            pos=[np.array([np.argwhere(m).mean(0) for m in ms]).reshape(-1,2) for ms in masks]
            for d in (0,1):
                f=4*d;row=geometry(masks[f],pos[f],film['track_masks'][w,f],truth[d,w])
                x=pair_features(pos,d,row['pair'])[0]
                edge=heads[s](torch.from_numpy(x)).numpy()>0
                count=components(row['n'],row['pair'][edge])[0];actual=len(set(row['tr']))
                ok=correct(row,edge);can=ok or outcome(row)=='possible';flags[s]&=[ok,can]
                eligible=actual==2
                den[s]+=[eligible,eligible,eligible,1,eligible]
                totals[s]+=[eligible and count==actual,eligible and ok,eligible*(count-actual),count-actual,eligible and can]
    return flags,totals,den


def run_one(root,panel,c,k):
    home=root.parent;ident=panel*1000000+c*200000+k*1000;folder=root/str(panel);folder.mkdir(exist_ok=True)
    out=folder/f'{ident}.npz';rejected=folder/f'{ident}.rejected'
    if out.exists() or rejected.exists():return
    held=panel not in (509,511);n=3+(k//4+c)%2;paint=settings(101+c,k,n,held);coats=coatings(ident,c,k,held)
    flags=np.ones((2,2,2,2,2),bool);totals=np.zeros((2,2,2,2,len(METRICS)));den=np.zeros_like(totals)
    refs=None;fallback=0;native=(k//2+c)%2;areas=np.full(2,np.nan)
    if not held:
        original=read(home/f'native-early-rotation-{panel}'/f'{ident}.pkl.gz')
    try:
        for q,t in np.ndindex(2,2):
            for i,size in enumerate(SIZES):
                first=None
                for j,move in enumerate(SIZES):
                    coefficient=.48 if i==j else .48*move/size
                    renderer=partial(render,sign=t,strength=coefficient,early_rotation=True,geometry_scale=size)
                    film=renderer(ident,c,k,n,paint,coats[q])
                    if i==j==native and not held:
                        assert hashlib.sha256(film['movies'][0,0].tobytes()).hexdigest()==original['starts'][q]
                    if first is None:first=film
                    else:
                        np.testing.assert_array_equal(first['movies'][:,:3],film['movies'][:,:3])
                        np.testing.assert_array_equal(first['movies'][0],film['movies'][0])
                        np.testing.assert_allclose(first['area'],film['area'],rtol=1e-12)
                    if np.isfinite(areas[i]):np.testing.assert_allclose(areas[i],film['area'],rtol=1e-12)
                    areas[i]=film['area']
                    truth=owners(film)
                    if truth is None:
                        fallback+=1
                        truth=painted_owners(film,ident,c,k,paint,coats[q],renderer)
                        if (truth<0).any():raise Reject('unwitnessed physical membership')
                    # Compare physical relations, independent of the numbering of the removal movies.
                    relation=truth[:,:,:,None]==truth[:,:,None,:]
                    np.testing.assert_array_equal(relation[0],relation[1])
                    if refs is None:refs=relation[0]
                    if not np.array_equal(refs,relation[0]):raise Reject('different physical partitions across conditions')
                    if i==j==native and not held:
                        for w in range(len(film['movies'])):
                            for d in (0,1):
                                base=original['rows'][0,q,t,d,w]['tr']
                                np.testing.assert_array_equal(base[:,None]==base,relation[d,w])
                    hit,total,weight=measure(film,truth,home)
                    flags[i,j,:,q]&=hit;totals[i,j,:,q]+=total;den[i,j,:,q]+=weight
    except Reject as ex:
        rejected.write_text(str(ex));return
    np.testing.assert_allclose(areas[1]/areas[0],(SIZES[1]/SIZES[0])**2,rtol=1e-10)
    if not held:
        with np.load(home/'native-repaint-student'/f'{panel}-layouts.npz') as baseline:
            np.testing.assert_array_equal(flags[native,native],baseline['flags'][c*24+k,0,:,:,1,:])
    assert (den>0).all()
    np.savez_compressed(out,flags=flags,rates=totals/den,fallback=fallback,areas=areas)


def study(root,panel):
    ranks=16 if panel==586 else 2
    with ProcessPoolExecutor(12) as pool:
        jobs=[pool.submit(run_one,root,panel,c,k) for c in range(4) for k in range(ranks)]
        for j in jobs:j.result()
    folder=root/str(panel);samples=[];raw=[];fallback=0
    for i in range(4*ranks):
        c,k=divmod(i,ranks);p=folder/f'{panel*1000000+c*200000+k*1000}.npz'
        if not p.exists():
            assert p.with_suffix('.rejected').exists();continue
        with np.load(p) as z:
            samples.append(z['flags']);raw.append(z['rates']);fallback+=int(z['fallback'])
    n=len(samples)
    out=dict(verified=n,requested=4*ranks,qualifies=n>=(61 if panel==586 else 7),repaint_fallbacks=fallback,
             rejected={p.stem:p.read_text() for p in folder.glob('*.rejected')},metrics=METRICS)
    if n:
        rates=np.stack(raw);flags=np.stack(samples);idx=np.random.default_rng(panel).integers(n,size=(10000,n))
        vals={'geometry_at_small_move':rates[:,1,0]-rates[:,0,0],'geometry_at_large_move':rates[:,1,1]-rates[:,0,1],
              'movement_at_small_geometry':rates[:,0,1]-rates[:,0,0],'movement_at_large_geometry':rates[:,1,1]-rates[:,1,0],
              'geometry_main':(rates[:,1]-rates[:,0]).mean(1),'movement_main':(rates[:,:,1]-rates[:,:,0]).mean(1)}
        out.update(complete=flags.sum(0).tolist(),rates=rates.mean(0).tolist(),contrasts={})
        for name,delta in vals.items():
            lo,hi=np.quantile(delta[idx].mean(1),[.025,.975],axis=0);mean=delta.mean(0)
            out['contrasts'][name]=dict(change=mean.tolist(),lower=lo.tolist(),upper=hi.tolist(),
                  passes_practical=bool(out['qualifies'] and (mean[:,1,1]>=.05).all() and (lo[:,1,1]>0).all()))
    (root/f'{panel}.json').write_text(json.dumps(out,indent=2)+'\n')
    return out['qualifies']


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args()
    if study(a.root,509):study(a.root,586)
