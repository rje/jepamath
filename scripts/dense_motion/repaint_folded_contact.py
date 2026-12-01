"""Transfer the visually selected contact observer to camouflaged folded chains."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path

import numpy as np
import torch

from dense_motion.connector_coat_data import painted_owners
from dense_motion.four_cap_transfer import build_chain
from dense_motion.group_consistency import correct
from dense_motion.initial_scale_confirmation import choose,multiscale
from dense_motion.local_contact import partition,requested_pixels,respond
from dense_motion.motion_evidence_held import window,locations,changed_masks
from dense_motion.native_marker_recovery import geometry
from dense_motion.native_motion_forecast import setup
from dense_motion.repaint_folded_transfer import load_rows
from dense_motion.repaint_scale_displacement import owners
from dense_motion.repaint_student_score import students
from dense_motion.sideways_contact_transfer import coatings,settings,render
from dense_motion.three_cap_assembly import Reject


def trial(ident,c,k,n,paint,coat,edit=False,*,shape,action=(-1,1)):
    return build_chain(ident,c,k,(.85,1.15)[(k//2+c)%2],True,n,graph='bend',chain_arrangement=shape,
         fold_clearance=True,contact=action,paint_override=paint,link_paint=coat,cap_evidence=True,
         end_departures=True,track_evidence=True,require_cap_visibility=False)


@torch.inference_mode()
def one(root,p,c,k,*,return_responses=False):
    torch.set_num_threads(1)
    home=root.parent
    ident=p*1000000+c*200000+k*1000
    fresh=p==620
    archive=None if fresh else load_rows(home/'repaint-folded-teaching'/str(p)/f'{ident}.pkl.gz')
    entry=root/str(p)/f'{ident}.npz'
    if fresh and return_responses:
        raise ValueError('Response audit is restricted to the existing teaching banks')
    observations={}
    if fresh and entry.exists():
        with np.load(entry) as z:
            return ident,str(z['rejection']) or None,z['flags'],z['stats'],z['hits']
    detectors,limits=setup(home);fitted=students(home/'native-repaint-student')
    cuts=json.loads((home/'contact-unscreened-507/first-cuts.json').read_text())['all']
    flags=np.ones((2,2,2,4),bool)
    stats=np.zeros((*flags.shape,3),int)
    hits=np.zeros((2,2,2,4),int)
    paint=settings(101+c,k,4,fresh)
    material=membership=None
    try:
        for g,shape in enumerate(('open','folded')):
            for q,coat in enumerate(coatings(ident,c,k,fresh)):
                args=(ident,c,k,4,paint,coat)
                renderer=partial(trial,shape=shape)
                f=renderer(*args);im=f['movies'][0,0]
                assert (im==f['movies']).all()
                passive_renderer=partial(render,sign=0,strength=.48,early_rotation=True,chain_arrangement=shape,fold_clearance=True)
                passive=passive_renderer(*args)
                if material is None:
                    material=f['area']
                np.testing.assert_allclose([f['area'],passive['area']],material,rtol=1e-12)
                if fresh:
                    caps=f['track_masks'][:,[0,4]]
                    if (caps.sum((-1,-2))<12).any() or (caps.sum(2)>1).any():
                        raise Reject('Initial or return cap footprint missing or overlapping')
                np.testing.assert_array_equal(passive['movies'][:,0],f['movies'][:,0])
                tr=owners(f)
                if tr is None:
                    tr=painted_owners(f,*args[:3],paint,coat,renderer)
                if (tr<0).any():
                    raise Reject('Unverified filmed ownership')
                if fresh:
                    passive_tr=owners(passive)
                    if passive_tr is None:
                        passive_tr=painted_owners(passive,ident,c,k,paint,coat,passive_renderer)
                    if (passive_tr[0]<0).any():
                        raise Reject('Missing passive initial membership')
                    rel=tr[...,None]==tr[...,None,:]
                    if membership is None:
                        membership=rel[0].copy()
                    if (not np.array_equal(membership,rel[0]) or not np.array_equal(rel[0],rel[1]) or
                        not np.array_equal(rel[0],passive_tr[0,:,:,None]==passive_tr[0,:,None,:]) or
                        len({world.tobytes() for world in rel[0]})!=8):
                        raise Reject('Filmed memberships disagree')
                returned={}
                for cap in range(4):
                    for sign in (-1,1):
                        probe=renderer(*args,action=(cap,sign))
                        assert (probe['movies'][:,[0,4]]==im).all()
                        returned[cap,sign]=probe['movies'][:,2]
                keep=window(f)
                for s,(selector,cut,_) in enumerate(detectors):
                    tensor=torch.from_numpy(im[None])
                    scaled,_=choose(selector,cut,tensor[0],f['empty'],keep,s,limits)
                    net=fitted[s][0]
                    heat=(multiscale(net,tensor) if scaled else net(tensor)[:,0].sigmoid().numpy())[0]
                    marks=locations(heat,keep,'centroid',cut)
                    masks=changed_masks(im,f['empty'],keep,marks)
                    pixels=requested_pixels(masks,marks)
                    centers=np.asarray([np.argwhere(m).mean(0) for m in masks]).reshape(-1,2)
                    for w,caps in enumerate(f['cap_masks']):
                        row=geometry(masks,centers,caps,tr[0,w])
                        if archive is not None:
                            old=archive[g,0,q,0,s,0,w]
                            for key in ('pair','anchor','ov','area'):
                                np.testing.assert_array_equal(row[key],old[key])
                            for endpoint in (0,1):
                                np.testing.assert_array_equal(tr[endpoint,w,:,None]==tr[endpoint,w],old['tr'][:,None]==old['tr'])
                        contact=caps[:,pixels[:,0],pixels[:,1]].T
                        hit=np.where(contact.sum(1)==1,contact.argmax(1),-1)
                        for sign in (-1,1):
                            response=np.asarray([respond(im,im if i<0 else returned[i,sign][w],masks) for i in hit]).reshape(len(hit),len(hit))
                            if return_responses:
                                from dense_motion.repaint_weak_regions import film_labels
                                pairs=np.transpose(np.triu_indices(len(hit),1))
                                labels=film_labels(im,f['departures'][w],masks,pairs)
                                observations[g,s,q,w,sign]=(response,labels)
                            # One request can group regions that respond together; leave all others separate.
                            n=len(hit);partial_response=np.zeros_like(response)
                            if n:
                                moving=response[0]>cuts[str(s)]
                                if moving[0]:
                                    partial_response[np.ix_(moving,moving)]=1.
                            arms=(response,np.zeros_like(response),partial_response,np.roll(response,1,axis=0))
                            hits[g,s,q]+=[len(set(hit[hit>=0])),4,len(hit),1]
                            for j,arm in enumerate(arms):
                                pairs,joins,count=partition(arm,cuts[str(s)])
                                row['pair']=pairs
                                exact=correct(row,joins)
                                flags[g,s,q,j]&=exact
                                stats[g,s,q,j]+=[exact,count==len(set(tr[0,w])),1]
    except Reject as exc:
        reason=str(exc);flags[:]=False;stats.fill(0);hits.fill(0)
    else:
        reason=''
    if fresh:
        tmp=entry.with_suffix('.tmp.npz')
        np.savez_compressed(tmp,rejection=reason,flags=flags,stats=stats,hits=hits)
        tmp.replace(entry)
    if return_responses:
        if reason:
            raise ValueError(f'Previously verified teacher rejected layout {ident}: {reason}')
        return observations
    return ident,reason or None,flags,stats,hits


def run(root):
    root.mkdir(parents=True,exist_ok=True)
    selections=json.loads((root.parent/'repaint-folded-teaching/pose-swap-layouts.json').read_text())
    result={};qual=True
    for p in (612,614):
        tasks=list(np.ndindex(4,2))+[tuple(v) for v in selections[str(p)]]
        with ProcessPoolExecutor(8) as pool:
            jobs=[pool.submit(one,root,p,c,k) for c,k in tasks]
            ids,reasons,flags,stats,hits=zip(*(job.result() for job in jobs))
        f=np.stack(flags);total=f.sum(0);h=np.sum(hits,axis=0)
        coverage=h[...,0]/h[...,1].clip(1)
        success=((total[...,0]>=12).all() and (coverage>=.85).all() and (total[1,...,:1]-total[1,...,1:]>=4).all())
        qual&=bool(success)
        result[p]=dict(attempted=16,rejected={i:v for i,v in zip(ids,reasons) if v},complete=total.tolist(),
                       queries=np.sum(stats,axis=0).tolist(),contact=h.tolist(),distinct_coverage=coverage.tolist(),qualifies=bool(success))
    (root/'pilot.json').write_text(json.dumps(dict(qualifies=qual,banks=result,
         arms=['all_contacts','stationary','single_contact','reassigned'],query_counts=['exact','count_correct','queries'],
         contact_counts=['distinct_caps_hit','physical_caps','requested_contacts','trials']),indent=2)+'\n')


def confirm(root):
    assert json.loads((root/'pilot.json').read_text())['qualifies']
    (root/'620').mkdir(exist_ok=True)
    with ProcessPoolExecutor(10) as pool:
        jobs=[pool.submit(one,root,620,c,k) for c,k in np.ndindex(4,16)]
        ids,reasons,flags,stats,hits=zip(*(job.result() for job in jobs))
    failed={i:v for i,v in zip(ids,reasons) if v}
    f=np.stack(flags);score=f.sum(0);h=np.sum(hits,axis=0)
    coverage=h[...,0]/h[...,1].clip(1)
    delta=f[:,1,...,:1].astype(int)-f[:,1,...,1:]
    geometry=f[:,1,...,0].astype(int)-f[:,0,...,0]
    draws=np.random.default_rng(620).integers(64,size=(10000,64))
    def compare(change):
        lo,hi=np.quantile(change[draws].sum(1),[.025,.975],axis=0)
        return dict(gain=change.sum(0).tolist(),lower=lo.tolist(),upper=hi.tolist())
    ok=(len(failed)<=3 and (score[...,0]>=48).all() and (coverage>=.85).all()
        and (geometry.sum(0)>=-5).all() and (delta.sum(0)>=16).all())
    (root/'620.json').write_text(json.dumps(dict(attempted=64,verified=64-len(failed),rejected=failed,
          qualifies=bool(ok),complete=score.tolist(),queries=np.sum(stats,axis=0).tolist(),
          contact=h.tolist(),distinct_coverage=coverage.tolist(),
          folded_vs_controls=compare(delta),folded_vs_open=compare(geometry)),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--confirm',action='store_true')
    a=p.parse_args()
    (confirm if a.confirm else run)(a.root)
