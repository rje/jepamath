"""Intervene on one lateral release while holding its physical magnitude fixed."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
import numpy as np
import torch
from dense_motion.connector_coat_data import painted_owners
from dense_motion.group_consistency import correct
from dense_motion.native_marker_recovery import readers
from dense_motion.repaint_corridor_evidence import evidence
from dense_motion.repaint_extra_links import forest
from dense_motion.repaint_factorial_teaching import ordinary_rows
from dense_motion.repaint_filmed_neighbors import features
from dense_motion.repaint_folded_cancellation import terminals
from dense_motion.repaint_folded_transfer import load_rows,trained
from dense_motion.repaint_scale_displacement import owners
from dense_motion.sideways_contact_transfer import coatings,render,settings
from dense_motion.three_cap_assembly import Reject
from dense_motion.two_weak_probes import components


def observed_result(r,prior):
    logits=prior(torch.from_numpy(r['prior_x'])).numpy()
    mask=forest(r['n'],r['pair'],np.argsort(-logits,kind='stable')) & r['frozen_join']
    n,grp=components(r['n'],r['pair'][mask])
    mapped=r['anchor'][[0,3]]
    ad=np.nan
    if min(mapped)>=0 and mapped[0]!=mapped[1] and all((r['anchor']==j).sum()==1 and
                r['ov'][j,i]>.5*r['area'][i] for i,j in zip((0,3),mapped)):
        ad=float(grp[mapped[0]]==grp[mapped[1]])
    return ad,correct(r,mask),n==len(set(r['tr']))


@torch.inference_mode()
def evaluate(root,p,path):
    torch.set_num_threads(1)
    dest=root/str(p)/(path.name.split('.')[0]+'.npz');reject=dest.with_suffix('.rejected')
    if dest.exists() or reject.exists():return
    ident=int(path.name.split('.')[0]);c,k=divmod((ident-p*1000000)//1000,200)
    home=root.parent;teach=home/'repaint-folded-teaching';archive=load_rows(path);motion,_=readers(home)
    whole=np.ones((2,2,2,2),bool);query=np.zeros((*whole.shape,3),int)
    errors=np.full((2,2,2,2,2,2,3),np.nan);ratios=np.zeros((2,2,2,2))
    try:
        for g,q,t in np.ndindex(2,2,2):
            args=(ident,c,k,4,settings(101+c,k,4,False),coatings(ident,c,k,False)[q])
            render_pair=partial(render,sign=t,strength=.48,early_rotation=True,chain_arrangement=('open','folded')[g],fold_clearance=True,record_positions=True)
            old=render_pair(*args);edited=partial(render_pair,reverse_last_release=True);new=edited(*args)
            np.testing.assert_array_equal(old['movies'][:,:3],new['movies'][:,:3])
            np.testing.assert_allclose(new['area'],old['area'],rtol=1e-12)
            caps=new['track_masks']
            if (caps.sum((-1,-2))<12).any() or (caps.sum(2)>1).any():raise Reject('Edited cap footprint missing or overlapping')
            truth=owners(new)
            if truth is None:truth=painted_owners(new,ident,c,k,args[4],args[5],edited)
            if (truth<0).any():raise Reject('Edited filmed membership unavailable')
            worlds={}
            for w in range(8):
                ref=archive[g,0,q,t,0,0,w]['tr']
                for d in (0,1):
                    np.testing.assert_array_equal(truth[d,w,:,None]==truth[d,w],ref[:,None]==ref)
                bits=tuple(ref[1:]!=ref[:-1]);worlds[bits]=w
                if not bits[-1]:np.testing.assert_array_equal(old['movies'][w],new['movies'][w])
            assert len(worlds)==8
            ws=[worlds[b] for b in ((0,0,0),(1,0,0),(0,0,1),(1,0,1))]
            for m,f in enumerate((old,new)):
                xyz=f['world_positions']
                rigid=xyz[ws[0]]
                link=np.diff(xyz-rigid[None],axis=2)
                if m==0:original=link
                else:
                    np.testing.assert_allclose(link[:,:,:2],original[:,:,:2],atol=1e-12)
                    np.testing.assert_allclose(link[:,:,2],-original[:,:,2],atol=1e-12)
                dist=np.linalg.norm(terminals(xyz[:,-1],ws),axis=1)
                ratios[g,q,t,m]=dist[2]/dist[:2].mean()
            for s,d,w,r in ordinary_rows(new,truth,home,include_centers=True):
                base=archive[g,0,q,t,s,d,w]
                delta=np.abs(new['movies'][w,4*d].astype(np.int16)-new['empty']).max(-1)
                color=evidence(r['centers'],r['pair'],delta)[1][:,:2]
                r['prior_x']=np.column_stack((features(r),color/255)).astype('f')
                r['frozen_join']=motion[s](torch.from_numpy(r['x'])).numpy()>0
                net,=trained(teach,(614 if p==612 else 612,),s,'material')
                if not (r['tr'][2]!=r['tr'][3]):
                    for key in ('pair','x','prior_x','frozen_join'):np.testing.assert_array_equal(r[key],base[key])
                for m,row in enumerate((base,r)):
                    ad,good,num=observed_result(row,net)
                    whole[g,s,q,m]&=good
                    query[g,s,q,m]+=[good,num,1]
                    if w in ws[1:]:errors[g,s,q,t,d,m,ws[1:].index(w)]=ad
    except Reject as exc:
        reject.write_text(str(exc));return
    tmp=dest.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,whole=whole,query=query,errors=errors,ratios=ratios)
    tmp.replace(dest)


def run(root):
    audit=json.loads((root.parent/'repaint-folded-cancellation/audit.json').read_text())
    assert audit['physical_cancellation'] and audit['behavior_link']
    mechanism=complete=True;banks={}
    for p in (612,614):
        folder=root/str(p);folder.mkdir(parents=True,exist_ok=True)
        src=root.parent/'repaint-folded-teaching'/str(p)
        files=sorted(src.glob('*.pkl.gz'))
        with ProcessPoolExecutor(10) as pool:
            jobs=[pool.submit(evaluate,root,p,path) for path in files]
            for job in jobs:job.result()
        blocks={k:[] for k in ('whole','query','errors','ratios')}
        for path in sorted(folder.glob('*.npz')):
            with np.load(path) as z:
                for key in blocks:blocks[key].append(z[key])
        whole,query,errors,ratio=[np.stack(blocks[k]) for k in blocks]
        n=len(whole);med=np.median(np.median(ratio,axis=(2,3)),axis=0)
        mechanism &= n>=.9*len(files) and med[1,1]>=1.5
        summary={}
        for g,s,q in np.ndindex(2,2,2):
            err=errors[:,g,s,q].reshape(n,4,2,3)
            good=np.isfinite(err).all((2,3));available=good.sum(1)
            keep=available>0
            vals=np.where(good[:,:,None,None],err,0).sum(1)[keep]/available[keep,None,None]
            if not len(vals):
                summary[f'{g}-{s}-{q}']=dict(matched=0)
                if g==1 and q==0:mechanism=False
                continue
            gain=vals[:,0]-vals[:,1]
            ids=np.random.default_rng([p,g,s,q]).integers(len(vals),size=(10000,len(vals)))
            ci=np.quantile(gain[ids].mean(1),[.025,.975],axis=0)
            diff=gain[:,2]-gain[:,1]
            if g==1 and q==0:
                mechanism&=bool(len(vals)>=.9*n and gain[:,2].mean()>=.10 and ci[0,2]>0 and diff.mean()>=.05)
            summary[f'{g}-{s}-{q}']=dict(matched=int(keep.sum()),observations=int(available.sum()),
                rates=vals.mean(0).tolist(),reduction=gain.mean(0).tolist(),lower=ci[0].tolist(),upper=ci[1].tolist(),
                double_minus_last=float(diff.mean()),specificity_interval=np.quantile(diff[ids].mean(1),[.025,.975]).tolist())
        score=whole.sum(0);change=score[...,1]-score[...,0]
        complete&=bool((change[1,:,0]>=4).all() and (change[0]>=-2).all())
        banks[p]=dict(original_attempts=64,original_verified=len(files),paired_verified=n,
            new_rejections={v.stem:v.read_text() for v in folder.glob('*.rejected')},whole=score.tolist(),query=query.sum(0).tolist(),
            median_ratio=med.tolist(),panels=summary)
    (root/'audit.json').write_text(json.dumps(dict(qualifies_mechanism=bool(mechanism),
        qualifies_whole_layout=bool(mechanism and complete),banks=banks,arms=['original','last_release_reversed']),
        indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path)
    run(p.parse_args().root)
