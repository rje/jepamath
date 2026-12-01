"""Measure whether opposing outer releases hide A–D relative motion in folded chains."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch
from dense_motion.repaint_extra_links import forest
from dense_motion.repaint_folded_transfer import load_rows,trained
from dense_motion.sideways_contact_transfer import coatings,render,settings
from dense_motion.two_weak_probes import components


def terminals(points,worlds):
    delta=points[worlds,3]-points[worlds,0]
    return delta[1:]-delta[0]


def joined(r,prior):
    endpoints=r['anchor'][[0,3]]
    if min(endpoints)<0 or len(set(endpoints))!=2:
        return np.nan
    for cap,index in zip((0,3),endpoints):
        if (r['anchor']==index).sum()!=1 or r['ov'][index,cap]<=.5*r['area'][cap]:
            return np.nan
    logits=prior(torch.from_numpy(r['prior_x'])).numpy()
    edges=forest(r['n'],r['pair'],np.argsort(-logits,kind='stable')) & r['frozen_join']
    _,group=components(r['n'],r['pair'][edges])
    return float(group[endpoints[0]]==group[endpoints[1]])


@torch.inference_mode()
def layout(root,p,path):
    torch.set_num_threads(1)
    ident=int(path.name.split('.')[0]);c,k=divmod((ident-p*1000000)//1000,200)
    rows=load_rows(path);reference=root.parent/'repaint-folded-teaching'
    ratios=np.zeros((2,2,2,2));errors=np.full((2,2,2,2,2,3),np.nan)
    for g,q,t in np.ndindex(2,2,2):
        shape=('open','folded')[g]
        args=(ident,c,k,4,settings(101+c,k,4,False),coatings(ident,c,k,False)[q])
        kw=dict(sign=t,strength=.48,early_rotation=True,chain_arrangement=shape,fold_clearance=True)
        film=render(*args,**kw,record_positions=True)
        if c==k==t==0:
            reference_film=render(*args,**kw)
            np.testing.assert_array_equal(film['movies'],reference_film['movies'])
        keys={}
        for w in range(8):
            tr=rows[g,0,q,t,0,0,w]['tr']
            keys[tuple(tr[:-1]!=tr[1:])]=w
        assert len(keys)==8
        worlds=[keys[bits] for bits in [(0,0,0),(1,0,0),(0,0,1),(1,0,1)]]
        physical=terminals(film['world_positions'][:,-1],worlds)
        np.testing.assert_allclose(physical[0]+physical[1],physical[2],atol=1.e-12)
        pixels=np.array([[np.argwhere(m).mean(0) for m in masks] for masks in film['track_masks'][:,-1]])
        for j,displacements in enumerate((physical,terminals(pixels,worlds))):
            length=np.linalg.norm(displacements,axis=1)
            ratios[g,q,t,j]=length[2]/length[:2].mean() if length[:2].mean()>0 else np.nan
        for s in (0,1):
            prior,=trained(reference,(614 if p==612 else 612,),s,'material')
            for d in (0,1):
                errors[g,s,q,t,d]=[joined(rows[g,0,q,t,s,d,w],prior) for w in worlds[1:]]
    return ratios,errors


def run(root):
    root.mkdir(exist_ok=True,parents=True);result={};physical_ok=behavior_ok=True
    for p in (612,614):
        src=root.parent/'repaint-folded-teaching'/str(p)
        files=sorted(src.glob('*.pkl.gz'))
        with ProcessPoolExecutor(10) as pool:
            jobs=[pool.submit(layout,root,p,f) for f in files]
            ratios,errors=map(np.stack,zip(*(j.result() for j in jobs)))
        np.savez_compressed(root/f'{p}.npz',ratios=ratios,errors=errors,ids=[f.name.split('.')[0] for f in files])
        data=np.nanmedian(ratios,axis=(2,3))
        median=np.nanmedian(data,axis=0)
        physical_ok&=bool(median[0,0]>1 and median[1,0]<.30)
        matched=np.isfinite(errors).all(-1)
        group_counts=matched.sum((4,5));sums=np.where(matched[...,None],errors,0.).sum((4,5))
        rates=np.divide(sums,group_counts[...,None],where=group_counts[...,None]>0,out=np.full_like(sums,np.nan))
        gains=rates[...,2]-rates[...,:2].mean(-1)
        panels={}
        for g,s,q in np.ndindex(2,2,2):
            vals=gains[:,g,s,q];eligible=np.isfinite(vals);n=int(eligible.sum())
            if n:
                rng=np.random.default_rng([p,g,s,q])
                resample=rng.integers(n,size=(10000,n));v=vals[eligible]
                bounds=np.quantile(v[resample].mean(1),[.025,.975]).tolist();diff=float(v.mean())
                rate=rates[eligible,g,s,q].mean(0).tolist()
            else:bounds=[None,None];diff=None;rate=[None]*3
            if g==1 and q==0:behavior_ok&=bool(n and diff>=.10 and bounds[0]>0)
            panels[f'{g}-{s}-{q}']=dict(layouts=n,fully_matched=int((group_counts[:,g,s,q]==4).sum()),
               comparable=int(group_counts[:,g,s,q].sum()),available=np.isfinite(errors[:,g,s,q]).sum((0,1,2)).tolist(),
               rates=rate,double_minus_singles=diff,interval=bounds)
        result[p]=dict(attempted=64,verified=len(files),rejected=[f.name for f in sorted(src.glob('*.rejected'))],
                        median_ratio=median.tolist(),ratio_quartiles=np.nanquantile(data,[.25,.75],axis=0).tolist(),panels=panels)
    (root/'audit.json').write_text(json.dumps(dict(physical_cancellation=physical_ok,behavior_link=behavior_ok,
             ratio_axes=['shape(open,folded)','source(world,rendered footprint centers)'],
             release_order=['A–B only','C–D only','both outer links'],banks=result),indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path)
    run(p.parse_args().root)
