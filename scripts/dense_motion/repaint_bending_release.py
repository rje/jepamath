"""Compare equal-length release paths inside a single ordinary five-frame film."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path

import numpy as np
import torch
from dense_motion.connector_coat_data import painted_owners
from dense_motion.native_marker_recovery import readers
from dense_motion.repaint_corridor_evidence import evidence
from dense_motion.repaint_factorial_teaching import ordinary_rows
from dense_motion.repaint_filmed_neighbors import features
from dense_motion.repaint_folded_cancellation import terminals
from dense_motion.repaint_folded_reversal import observed_result
from dense_motion.repaint_folded_transfer import load_rows,trained
from dense_motion.repaint_scale_displacement import owners
from dense_motion.sideways_contact_transfer import coatings,render,settings
from dense_motion.three_cap_assembly import Reject


def local_steps(xyz,rigid_id):
    edges=np.diff(xyz,axis=2)
    rigid=edges[rigid_id]
    unit=rigid/np.linalg.norm(rigid,axis=-1,keepdims=True)
    residual=edges-rigid[None]
    normal=unit[:,:,[1,0]]*[-1,1]
    return np.stack(((residual*unit).sum(-1),(residual*normal).sum(-1)),axis=-1)


def rank_join(r,logits):
    anchors=r['anchor']
    if len(set(anchors))!=4 or min(anchors)<0:return np.nan
    if any(r['ov'][v,i]<=.5*r['area'][i] for i,v in enumerate(anchors)):return np.nan
    pairs={tuple(edge):j for j,edge in enumerate(r['pair'])}
    bc=tuple(sorted(anchors[[1,2]]));ad=tuple(sorted(anchors[[0,3]]))
    if bc not in pairs or ad not in pairs:return np.nan
    x,y=logits[pairs[bc]],logits[pairs[ad]]
    return float(x>y)+.5*float(x==y)


@torch.inference_mode()
def layout(root,p,c,k):
    torch.set_num_threads(1)
    dest=root/str(p)/f'{p*1000000+c*200000+k*1000}.npz'
    reject=dest.with_suffix('.rejected')
    if dest.exists() or reject.exists():return
    ident=int(dest.stem);home=root.parent;teach=home/'repaint-folded-teaching';move,_=readers(home)
    archive=load_rows(teach/str(p)/f'{ident}.pkl.gz')
    whole=np.ones((2,2,2,2),bool)
    results=np.full((2,2,2,2,2,2,2,3),np.nan)
    ratios=np.zeros((2,2,2,2))
    try:
        for g,q,t in np.ndindex(2,2,2):
            args=(ident,c,k,4,settings(101+c,k,4,False),coatings(ident,c,k,False)[q])
            renderer=partial(render,sign=t,strength=.48,early_rotation=True,chain_arrangement=('open','folded')[g],
                             fold_clearance=True,record_positions=True)
            original=renderer(*args)
            worlds={}
            for w in range(8):
                tr=archive[g,0,q,t,0,0,w]['tr'];worlds[tuple(tr[1:]!=tr[:-1])]=w
            ws=[worlds[bits] for bits in ((0,0,0),(1,0,0),(0,0,1),(1,0,1))]
            straight=local_steps(original['world_positions'],ws[0])
            previous=None
            for m,schedule in enumerate(('common','opposed')):
                active_render=partial(renderer,release_bend=schedule)
                film=active_render(*args);rgb=film['movies'];caps=film['track_masks']
                if (caps.sum((-1,-2))<12).any() or (caps.sum(2)>1).any():
                    raise Reject('Cap footprints overlap or fall below minimum area')
                np.testing.assert_allclose(film['area'],original['area'],rtol=1e-12)
                np.testing.assert_array_equal(rgb[:,:4],original['movies'][:,:4])
                observed=owners(film)
                if observed is None:observed=painted_owners(film,ident,c,k,args[4],args[5],active_render)
                if (observed<0).any():raise Reject('Missing filmed membership')
                local=local_steps(film['world_positions'],ws[0])
                travel=np.linalg.norm(np.diff(local,axis=1),axis=-1).sum(1)
                np.testing.assert_allclose(travel,np.linalg.norm(straight[:,-1],axis=-1),atol=1e-12)
                if previous is not None:
                    np.testing.assert_allclose(np.linalg.norm(local,axis=-1),np.linalg.norm(previous,axis=-1),atol=1e-12)
                dist=np.linalg.norm(terminals(film['world_positions'][:,-1],ws),axis=1)
                ratios[g,q,t,m]=dist[2]/dist[:2].mean()
                for bits,w in worlds.items():
                    ref=archive[g,0,q,t,0,0,w]['tr']
                    for d in (0,1):np.testing.assert_array_equal(observed[d,w,:,None]==observed[d,w],ref[:,None]==ref)
                    if m and not bits[-1]:np.testing.assert_array_equal(rgb[w],first_rgb[w])
                if m==0:first_rgb=rgb.copy()
                previous=local
                for s,d,w,row in ordinary_rows(film,observed,home,include_centers=True):
                    delta=np.abs(rgb[w,4*d].astype(np.int16)-film['empty']).max(-1)
                    mat=evidence(row['centers'],row['pair'],delta)[1][:,:2]
                    row['prior_x']=np.column_stack((features(row),mat/255)).astype('f')
                    logits=move[s](torch.from_numpy(row['x'])).numpy();row['frozen_join']=logits>0
                    prior,=trained(teach,(614 if p==612 else 612,),s,'material')
                    ad,hit,_=observed_result(row,prior);whole[g,s,q,m]&=hit
                    if w in ws[2:]:
                        results[g,s,q,t,d,m,ws[2:].index(w)]=[ad,hit,rank_join(row,logits)]
    except Reject as exc:
        reject.write_text(str(exc));return
    tmp=dest.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,whole=whole,results=results,ratios=ratios)
    tmp.replace(dest)


def run(root):
    ok=physics=True;out={}
    for p in (612,614):
        folder=root/str(p);folder.mkdir(exist_ok=True,parents=True)
        with ProcessPoolExecutor(5) as pool:
            jobs=[pool.submit(layout,root,p,c,k) for c,k in np.ndindex(4,2)]
            for job in jobs:job.result()
        blocks={name:[] for name in ('whole','results','ratios')}
        for path in sorted(folder.glob('*.npz')):
            with np.load(path) as z:
                for key in blocks:blocks[key].append(z[key])
        n=len(blocks['whole']);rejected={v.stem:v.read_text() for v in folder.glob('*.rejected')}
        assert n+len(rejected)==8
        if not n:
            out[p]=dict(attempted=8,verified=0,rejected=rejected)
            ok=physics=False;continue
        f,r,ratio=map(np.stack,blocks.values());summaries={}
        median=np.median(np.median(ratio,axis=(2,3)),axis=0)
        phys=n>=7 and median[1,0]<.3 and median[1,1]>1.2
        physics&=bool(phys)
        score=f.sum(0);ok&=bool((score[0,...,1]>=score[0,...,0]-1).all())
        for g,s,q in np.ndindex(2,2,2):
            for w in (0,1):
                # Match the two movies per turn/query separately for each observed metric.
                x=r[:,g,s,q,:,:,:,w,:].reshape(n,4,2,3)
                valid=np.isfinite(x).all(2);rates=[];coverage=[]
                for j in range(3):
                    keep=valid[:,:,j];num=keep.sum(1);eligible=num>0
                    val=np.where(keep[:,:,None],x[:,:,:,j],0).sum(1)[eligible]/num[eligible,None]
                    rates.append(val.mean(0).tolist() if len(val) else [None,None])
                    coverage.append(float(keep.mean()))
                summaries[f'{g}-{s}-{q}-{w}']=dict(rates=rates,coverage=coverage)
                if g==1 and q==0 and w==1:
                    ad,exact,rank=rates
                    ok&=bool(min(coverage)>=.70 and ad[0]-ad[1]>=.10 and exact[1]-exact[0]>=.10 and rank[1]>rank[0])
        out[p]=dict(attempted=8,verified=n,rejected=rejected,complete=score.tolist(),median_ratio=median.tolist(),panels=summaries)
    (root/'pilot.json').write_text(json.dumps(dict(qualifies=bool(ok and physics),qualifies_physics=physics,banks=out,
           arms=['common_bend','opposed_last_bend'],metrics=['false_ad','exact_groups','bc_ranked_over_ad'],
           worlds=['last_only','outer_double']),indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path)
    run(p.parse_args().root)
