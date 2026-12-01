"""Measure the causal contribution of each physical connector to image evidence."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch

from dense_motion.motion_evidence_held import window
from dense_motion.repaint_corridor_evidence import evidence
from dense_motion.repaint_folded_predict import observe
from dense_motion.repaint_folded_transfer import trained,load_rows
from dense_motion.sideways_contact_transfer import settings,coatings,render


@torch.inference_mode()
def layout(root,p,c,k):
    torch.set_num_threads(1)
    ident=p*1000000+c*200000+k*1000
    rows=load_rows(root/str(p)/f'{ident}.pkl.gz')
    physical=np.zeros((2,2,2,3),int)  # paint, active, endpoint, count/sufficient pixels/area
    paired=np.zeros((2,2,2,2,3))  # seed, paint, active, endpoint, effects
    pairs=np.zeros((2,2,2,2),int)  # total physical links and paired measurements
    for q,t in np.ndindex(2,2):
        args=(ident,c,k,4,settings(101+c,k,4,False),coatings(ident,c,k,False)[q])
        kwargs=dict(sign=t,strength=.48,early_rotation=True,chain_arrangement='folded',fold_clearance=True)
        film=render(*args,**kwargs,individual_link_evidence=True)
        if c==k==t==0:
            ref=render(*args,**kwargs)
            np.testing.assert_array_equal(ref['movies'],film['movies'])
            np.testing.assert_array_equal(ref['track_masks'],film['track_masks'])
        for w,clip in enumerate(film['movies']):
            tr=rows[1,0,q,t,0,0,w]['tr']
            active=tr[1:]==tr[:-1]
            for d,f in ((0,0),(1,4)):
                cap=film['track_masks'][w,f].any(0)
                images=film['individual_link_removals'][w,d]
                diff=np.abs(clip[f].astype(np.int16)-images).max(-1)
                areas=((diff>10)&~cap).sum((1,2))
                for j,area in enumerate(areas):
                    physical[q,int(active[j]),d]+=[1,area>=3,area]
            for s in (0,1):
                net,=trained(root,(614 if p==612 else 612,),s,'material')
                pos,_,contrast=observe(root.parent,clip,film['empty'],window(film),s)
                effects=np.full((2,3,3),np.nan)
                for d,f in ((0,0),(1,4)):
                    row=rows[1,0,q,t,s,d,w]
                    candidates={tuple(edge):i for i,edge in enumerate(row['pair'])}
                    for j,state in enumerate(active):
                        anchors=row['anchor'];left,right=anchors[j:j+2]
                        if min(left,right)<0 or left==right:
                            continue
                        if (anchors==left).sum()!=1 or (anchors==right).sum()!=1:
                            continue
                        if min(row['ov'][left,j]/row['area'][j], row['ov'][right,j+1]/row['area'][j+1])<=.5:
                            continue
                        edge=tuple(sorted((left,right)))
                        if edge not in candidates:
                            continue
                        i=candidates[edge]
                        pair=np.asarray([edge])
                        old=row['prior_x'][i].copy()
                        raw=evidence(pos[f],pair,contrast[f])[1][0,:2]
                        np.testing.assert_array_equal((raw/255).astype('f'),old[7:])
                        bare=film['individual_link_removals'][w,d,j]
                        stripped=np.abs(bare.astype(np.int16)-film['empty']).max(-1)
                        blank=evidence(pos[f],pair,stripped)[1][0,:2]
                        updated=old.copy();updated[7:]=blank/255
                        logits=net(torch.from_numpy(np.stack((old,updated)))).numpy()
                        effects[d,j]=[*list(raw-blank),logits[0]-logits[1]]
                for j,on in enumerate(active):
                    good=np.isfinite(effects[:,j]).all()
                    pairs[s,q,int(on)]+=[1,good]
                    if good:
                        paired[s,q,int(on)]+=effects[:,j]
    return physical,pairs,paired


def run(root):
    extra=json.loads((root/'pose-swap-layouts.json').read_text())
    results={};priority=True
    for p in (612,614):
        layouts=list(np.ndindex(4,2))+[tuple(v) for v in extra[str(p)]]
        assert len(set(layouts))==16
        with ProcessPoolExecutor(8) as pool:
            jobs=[pool.submit(layout,root,p,c,k) for c,k in layouts]
            physical,pairs,values=map(np.stack,zip(*(j.result() for j in jobs)))
        np.savez_compressed(root/f'connector-ablation-{p}.npz',physical=physical,pairs=pairs,effects=values)
        known=pairs[...,1]>0
        unit=np.divide(values,pairs[...,1,None,None],out=np.full_like(values,np.nan),where=known[...,None,None])
        change=unit[:,:,:,:,1]-unit[:,:,:,:,0]
        rng=np.random.default_rng(p+637)
        bounds=np.full((2,*change.shape[1:]),np.nan)
        for s,q,a in np.ndindex(2,2,2):
            available=change[known[:,s,q,a],s,q,a]
            if len(available):
                ids=rng.integers(len(available),size=(10000,len(available)))
                bounds[:,s,q,a]=np.quantile(available[ids].mean(1),[.025,.975],axis=0)
        visible=physical[...,1]/physical[...,0]
        priority&=bool(visible[:,0,0,1].mean()>=.90 and
                       (np.nanmean(change,axis=0)[:,0,0,0]<=-2).all() and (bounds[1,:,0,0,0]<0).all())
        results[p]=dict(layouts=len(layouts),visible_fraction=visible.mean(0).tolist(),
                        physical_totals=physical.sum(0).tolist(),matched=pairs.sum(0).tolist(),contributing_layouts=known.sum(0).tolist(),
                        effects=np.nanmean(unit,axis=0).tolist(),later_minus_first=np.nanmean(change,axis=0).tolist(),
                        lower=bounds[0].tolist(),upper=bounds[1].tolist())
    (root/'connector-ablation.json').write_text(json.dumps(dict(banks=results,
        qualifies_displaced_material=priority,metrics=['center_minus_flanks_rgb','center_rgb','material_logit'],
        effect_axes=['seed','paint','active','endpoint','metric'],
        visibility_axes=['paint','active','endpoint'],matched_counts=['all_physical','paired_at_both_endpoints']),
        indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    run(p.parse_args().root)
