"""Test native evidence for intervening material against a shorter non-neighbor."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np
import torch
from scipy.ndimage import map_coordinates
from dense_motion.initial_scale_confirmation import choose,multiscale
from dense_motion.motion_evidence_held import changed_masks,locations,window
from dense_motion.native_marker_recovery import geometry
from dense_motion.native_motion_forecast import setup
from dense_motion.repaint_student_score import students
from dense_motion.repaint_weak_regions import film_labels
from dense_motion.sideways_contact_transfer import coatings,render,settings


def evidence(centers,pairs,contrast):
    begin,end=centers[pairs[:,0]],centers[pairs[:,1]]
    v=end-begin
    length=np.linalg.norm(v,axis=1)
    normal=v[:,::-1]*[-1,1]/length[:,None]
    mid=begin[:,None]+v[:,None]*np.array([.35,.425,.50,.575,.65])[None,:,None]
    average=[]
    for shift in (0.,-2.,2.):
        points=mid+shift*normal[:,None,:]
        average.append(map_coordinates(contrast.astype(float),points.transpose(2,0,1),order=1,mode='nearest').mean(1))
    center=average[0];flank=(average[1]+average[2])/2
    return length,np.stack([center-flank,center,flank],axis=1)


@torch.inference_mode()
def layout(root,p,c,k):
    torch.set_num_threads(1);home=root.parent;ident=p*1000000+c*200000+k*1000
    assert (home/'repaint-folded-clearance'/str(p)/f'{ident}.npz').exists()
    nets=students(home/'native-repaint-student');detectors,limits=setup(home)
    out=np.zeros((2,2,2,6))
    for g,shape in enumerate(('open','folded')):
        for q,coat in enumerate(coatings(ident,c,k,True)):
            f=render(ident,c,k,4,settings(101+c,k,4,True),coat,sign=0,strength=.48,early_rotation=True,
                     chain_arrangement=shape,fold_clearance=True)
            im=f['movies'][0,0];keep=window(f);t=torch.from_numpy(im[None]);empty=f['empty']
            np.testing.assert_array_equal(f['movies'][:,0],np.broadcast_to(im,f['movies'][:,0].shape))
            for s,(selector,cut,_) in enumerate(detectors):
                scaled,_=choose(selector,cut,t[0],empty,keep,s,limits)
                h=(multiscale(nets[s][0],t) if scaled else nets[s][0](t)[:,0].sigmoid().numpy())[0]
                masks=changed_masks(im,empty,keep,locations(h,keep,'centroid',cut))
                centers=np.array([np.argwhere(m).mean(0) for m in masks]).reshape(-1,2)
                pairs=np.array([(i,j) for i in range(len(masks)) for j in range(i+1,len(masks))
                                if np.linalg.norm(centers[i]-centers[j])<=16.],int).reshape(-1,2)
                if not len(pairs):continue
                y=np.stack([film_labels(im,removed,masks,pairs) for removed in f['departures']])
                valid=np.isfinite(y).all(0);target=(y==0).mean(0)>=.5
                lengths,scores=evidence(centers,pairs,np.abs(im.astype(np.int16)-empty).max(-1))
                stats=out[g,s,q];stats[-2:]=[valid.sum(),len(valid)]
                for i in np.flatnonzero(valid&~target):
                    incident=np.isin(pairs,pairs[i]).any(1)
                    possibles=np.flatnonzero(valid&target&incident&(lengths>=lengths[i]))
                    if len(possibles):
                        j=possibles[np.argmin(lengths[possibles])]
                        diff=scores[j]-scores[i];stats[:3]+=(diff>0)+.5*(diff==0)
                        stats[3]+=1
    return out


def study(root):
    verdict=True;res={}
    for p in (604,608):
        with ProcessPoolExecutor(8) as pool:
            jobs=[pool.submit(layout,root,p,c,k) for c,k in np.ndindex(4,2)]
            vals=np.stack([j.result() for j in jobs])
        ratios=np.divide(vals[...,:3],vals[...,3,None],where=vals[...,3,None]>0,out=np.full(vals[...,:3].shape,np.nan))
        result=np.full((2,2,2,3),np.nan);bounds=np.full((2,*result.shape),np.nan)
        covered=(vals[...,3]>0).sum(0);label=vals[...,4].sum(0)/vals[...,5].sum(0).clip(1)
        rng=np.random.default_rng(p)
        for g,s,q in np.ndindex(2,2,2):
            v=ratios[:,g,s,q];v=v[np.isfinite(v[:,0])]
            if len(v):
                result[g,s,q]=v.mean(0)
                sample=rng.integers(len(v),size=(10000,len(v)))
                bounds[:,g,s,q]=np.quantile(v[sample].mean(1),[.025,.975],axis=0)
        def clean(array):
            return np.where(np.isfinite(array),array,None).tolist()
        res[p]=dict(covered_layouts=covered.tolist(),comparison_counts=vals[...,3].sum(0).astype(int).tolist(),
                    label_coverage=label.tolist(),success=clean(result),lower=clean(bounds[0]),upper=clean(bounds[1]))
        verdict &= bool((covered[1]>=6).all() and (label[1]>=.90).all() and (result[1,:,:,0]>=.75).all())
    (root/'result.json').write_text(json.dumps(dict(qualifies=verdict,metrics=['center_minus_flanks','center','flanks'],panels=res),indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();a.root.mkdir(exist_ok=True);study(a.root)
