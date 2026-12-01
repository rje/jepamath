"""Compare ordinary predictions across physically witnessed one-group splits."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import gzip
import json
from pathlib import Path
import pickle

import numpy as np
import torch
from dense_motion.group_consistency import correct
from dense_motion.initial_scale_confirmation import choose,multiscale
from dense_motion.localizing_a_split import predictions,metrics as transition_metrics
from dense_motion.motion_evidence_held import changed_masks,locations,window
from dense_motion.native_forecast_groups import pair_features,rows_for
from dense_motion.native_marker_recovery import geometry,readers
from dense_motion.native_motion_forecast import setup
from dense_motion.one_object_difference import refinements
from dense_motion.repaint_student_score import students
from dense_motion.repaint_weak_regions import film_labels
from dense_motion.sideways_contact_transfer import coatings,render,settings

PAIR_METRICS=('inverted_or_tied','below_one','correct_both','join_both','split_both','wrong_both')
SPLIT_METRICS=('delta_one','both_counts','both_memberships','exact_split','shifted_delta','shifted_split','witnessed')


def weighted_points(masks,contrast):
    native=[];weighted=[]
    for mask in masks:
        pixels=np.argwhere(mask)
        intensity=contrast[tuple(pixels.T)]
        weight=np.minimum(intensity/np.quantile(intensity,.90),1.)
        native.append(pixels.mean(0));weighted.append(np.average(pixels,axis=0,weights=weight))
    return [np.asarray(points).reshape(-1,2) for points in (native,weighted)]


@torch.inference_mode()
def collect(root,panel,c,k):
    torch.set_num_threads(1)
    ident=panel*1000000+c*200000+k*1000;dest=root/str(panel)/f'{ident}.pkl.gz'
    if dest.exists():return
    home=root.parent;n=3+(k//4+c)%2
    paint,coats=settings(101+c,k,n,False),coatings(ident,c,k,False)
    detectors,limits=setup(home);fitted=students(home/'native-repaint-student')
    heads,cuts=readers(home);records={}
    for a,source in enumerate(('repaint-weak-grouping','repaint-shared-threshold')):
        reference=rows_for(home/source/str(panel)/dest.name)
        assert reference is not None
        for q,t in np.ndindex(2,2):
            film=render(ident,c,k,n,paint,coats[q],sign=t,strength=(.48,.96)[a],early_rotation=True)
            clipbank=film['movies'];start=clipbank[0,0]
            assert (clipbank[:,0]==start).all()
            keep=window(film);frames=torch.from_numpy(clipbank.reshape(-1,128,128,3))
            contrast=np.abs(clipbank.astype(np.int16)-film['empty']).max(-1)
            for s,(selector,cut,_) in enumerate(detectors):
                flag,_=choose(selector,cut,frames[0],film['empty'],keep,s,limits)
                net=fitted[s][0];heat=multiscale(net,frames) if flag else net(frames)[:,0].sigmoid().numpy()
                for w,clip in enumerate(clipbank):
                    masks=[changed_masks(im,film['empty'],keep,locations(h,keep,'centroid',cut))
                           for im,h in zip(clip,heat[5*w:5*w+5],strict=True)]
                    base,weighted=zip(*(weighted_points(m,im) for m,im in zip(masks,contrast[w],strict=True)))
                    for d in (0,1):
                        f=4*d;ref=reference[s,q,t,d,w]
                        row=geometry(masks[f],base[f],film['track_masks'][w,f],ref['tr'])
                        for name in ('pair','anchor','ov','area'):
                            np.testing.assert_array_equal(row[name],ref[name])
                        if d==0 and w:
                            np.testing.assert_array_equal(row['pair'],records[a,q,t,s,d,0]['pair'])
                        row['y']=film_labels(clip[f],film['end_departures' if d else 'departures'][w],masks[f],row['pair'])
                        np.testing.assert_array_equal(row['y'],ref['y'])
                        x=pair_features(base,d,row['pair'])[0]
                        np.testing.assert_array_equal(x,ref['single_forecast'][0])
                        v=x.copy();v[:,1:9]=pair_features(weighted,d,row['pair'],match_positions=base)[0][:,1:9]
                        row['x']=v
                        row['logits']=np.stack([heads[s](torch.from_numpy(z)).numpy() for z in (x,v)])-(cuts[s] if a else 0.)
                        records[a,q,t,s,d,w]=row
    tmp=dest.with_suffix('.tmp')
    with gzip.open(tmp,'wb',compresslevel=2) as stream:pickle.dump(records,stream,protocol=5)
    tmp.replace(dest)


def measure(root,panel,c,k):
    ident=panel*1000000+c*200000+k*1000
    with gzip.open(root/str(panel)/f'{ident}.pkl.gz','rb') as f:rows=pickle.load(f)
    flags=np.ones((2,2,2,2,2),bool)  # strength, seed, paint, method, endpoint
    repaired=np.ones(flags.shape[:-1],bool)
    margins=np.zeros((*repaired.shape,len(PAIR_METRICS)),int)
    changes=np.zeros(repaired.shape,int)
    splits=np.zeros((*repaired.shape,len(SPLIT_METRICS)))
    worlds=sorted({key[-1] for key in rows})
    for a,s,q,t,method in np.ndindex(2,2,2,2,2):
        ends=[]
        for d in (0,1):
            group=[rows[a,q,t,s,d,w] for w in worlds]
            edges=[v['logits'][method]>0 for v in group]
            pred=[predictions(r,e) for r,e in zip(group,edges,strict=True)]
            flags[a,s,q,method,d]&=all(p[-1] for p in pred)
            ends.append((group,edges,pred))
        group,edges,pred=ends[0]
        truth=np.array([v['tr'] for v in group])
        count=np.array([len(set(y)) for y in truth])
        rel=(truth[:,:,None]==truth[:,None,:]).astype(np.int8)
        pairs=refinements(truth);ii,jj=np.array(pairs).T
        vals=transition_metrics(pred,count,rel,ii,jj)
        repair=[edge.copy() for edge in edges];seen=0
        for i,j in pairs:
            before,after=group[i],group[j]
            mask=(before['y']==0)&(after['y']==1)
            seen+=bool(mask.any())
            margin=before['logits'][method]-after['logits'][method]
            weak=mask&(margin<1)
            repair[i][weak]=True;repair[j][weak]=False
            pre,post=edges[i][mask],edges[j][mask]
            metrics=(margin[mask]<=0,margin[mask]<1,pre&~post,pre&post,~pre&~post,~pre&post)
            margins[a,s,q,method]+=[v.sum() for v in metrics]
            changes[a,s,q,method]+=mask.sum()
        repaired[a,s,q,method]&=all(correct(r,e) for r,e in zip(group,repair,strict=True))
        splits[a,s,q,method]+=np.r_[vals,seen/len(pairs)]/2
    with np.load(root.parent/'repaint-foreground-coverage'/str(panel)/f'{ident}.npz') as z:
        np.testing.assert_array_equal(flags.all(-1),z['flags'][...,[0,3]])
    return flags,repaired,splits,margins,changes


def run(root):
    for panel in (509,511):
        (root/str(panel)).mkdir(parents=True,exist_ok=True)
        with ProcessPoolExecutor(12) as pool:
            jobs=[pool.submit(collect,root,panel,c,k) for c,k in np.ndindex(4,24)]
            for j in jobs:j.result()
            jobs=[pool.submit(measure,root,panel,c,k) for c,k in np.ndindex(4,24)]
            flags,repaired,splits,raw,den=map(np.stack,zip(*(j.result() for j in jobs)))
        assert ((raw[...,2:].sum(-1))==den).all()
        rates=np.divide(raw,den[...,None],where=den[...,None]>0,out=np.full(raw.shape,np.nan))
        np.savez_compressed(root/f'{panel}-layouts.npz',flags=flags,repaired=repaired,splits=splits,rates=rates,den=den)
        endpoint=np.stack([flags.all(-1),~flags[...,0]&flags[...,1],flags[...,0]&~flags[...,1],~flags.any(-1)],axis=-1)
        assert np.all(endpoint.sum(-1)==1)
        idx=np.random.default_rng(panel).integers(96,size=(10000,96))
        out=dict(verified=96,endpoint_order=['both_right','start_only_failed','end_only_failed','both_failed'],
                 complete=endpoint.sum(0).tolist(),start_complete=flags[...,0].sum(0).tolist(),
                 repaired_start=repaired.sum(0).tolist(),eligible_layouts=(den>0).sum(0).tolist())
        for name,v,labels in [('transitions',splits,SPLIT_METRICS),('physical_pairs',rates,PAIR_METRICS)]:
            # Resample one metric at a time to avoid constructing a large bootstrap tensor.
            bounds=[np.nanquantile(np.nanmean(v[...,m][idx],axis=1),[.025,.975],axis=0) for m in range(len(labels))]
            lo,hi=np.stack(bounds,-1)
            out[name]=dict(labels=labels,mean=np.nanmean(v,axis=0).tolist(),lower=lo.tolist(),upper=hi.tolist())
        (root/f'{panel}.json').write_text(json.dumps(out,indent=2)+'\n')
    vals=[]
    for p in (509,511):
        z=json.loads((root/f'{p}.json').read_text())
        take=(0,slice(None),1,1)
        cover=np.asarray(z['transitions']['mean'])[take][...,-1]
        pair=np.asarray(z['physical_pairs']['mean'])[take]
        gain=(np.asarray(z['repaired_start'])-np.asarray(z['start_complete']))[take]
        vals.append(np.stack([cover,pair[:,0],pair[:,1],gain],axis=-1))
    avg=np.mean(vals,axis=0)
    (root/'decision.json').write_text(json.dumps(dict(values=avg.tolist(),metrics=['coverage','inverted_or_tied','below_one','initial_layout_gain'],
                 qualifies=bool((avg>=np.array([.90,.05,.10,6])).all())),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path)
    run(p.parse_args().root)
