"""Evaluate frozen repaint students and controls using single ordinary RGB movies."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from dense_motion.repaint_center_data import center
from dense_motion.group_consistency import correct
from dense_motion.initial_scale_confirmation import multiscale
from dense_motion.localized_probes import read
from dense_motion.motion_evidence_held import changed_masks,locations,window
from dense_motion.native_forecast_groups import pair_features
from dense_motion.native_marker_recovery import geometry,readers
from dense_motion.native_motion_forecast import setup
from dense_motion.native_strong_separation import gather,paired_rows
from dense_motion.passive_proposal_ceiling import outcome
from dense_motion.repaint_student_fit import ARMS,model
from dense_motion.sideways_contact_transfer import coatings,render,settings


@lru_cache(maxsize=1)
def students(root):
    nets=[]
    for s in (0,1):
        group=[]
        for arm in ARMS:
            net=model()
            net.load_state_dict(torch.load(root/'results'/f'{s}-{arm}.pt',weights_only=True,map_location='cpu'))
            group.append(net.eval())
        nets.append(group)
    return nets


def matched_count(reference, prediction, limit):
    if not len(reference) or not len(prediction):
        return 0
    distances=cdist(reference,prediction)
    eligible=distances<=limit
    cost=np.where(eligible,distances,(1+min(distances.shape))*(1+limit))
    i,j=linear_sum_assignment(cost)
    return int(eligible[i,j].sum())


@torch.inference_mode()
def scene(root,panel,c,k):
    home=root.parent
    ident=panel*1000000+c*200000+k*1000
    samples=paired_rows(home,panel,ident)
    if samples is None:return None
    choices=read(home/f'native-strong-rotation-{panel}'/f'{ident}.pkl.gz')['scale_choices']
    n=3+(k//4+c)%2
    reserved=panel==572
    paint=settings(101+c,k,n,reserved)
    original,_=setup(home)
    fitted=students(root)
    heads,strong_cuts=readers(home)
    flags=np.ones((2,2,2,4,2),bool)
    measurements=np.zeros((2,2,2,4,10),int)
    for a,strength in enumerate((.48,.96)):
        tray_markers={}
        for q,coat in enumerate(coatings(ident,c,k,reserved)):
            for t in (0,1):
                film=render(ident,c,k,n,paint,coat,sign=t,early_rotation=True,strength=strength)
                keep=window(film)
                tensor=torch.from_numpy(film['movies'].reshape(-1,128,128,3))
                for s,(base,cut,_) in enumerate(original):
                    for j,det in enumerate((base,*fitted[s])):
                        use_scale=choices[s,q][0]
                        heat=multiscale(det,tensor) if use_scale else det(tensor)[:,0].sigmoid().numpy()
                        for w,clip in enumerate(film['movies']):
                            marks=[locations(hm,keep,'centroid',cut) for hm in heat[5*w:5*w+5]]
                            if q==0 and j==0:
                                tray_markers[t,s,w]=marks
                            masks=[changed_masks(im,film['empty'],keep,xy) for im,xy in zip(clip,marks)]
                            stats=measurements[a,s,q,j]
                            for part_masks,found,teacher in zip(film['track_masks'][w],marks,tray_markers[t,s,w]):
                                truth=np.array([center(cap) for cap in part_masks])
                                hits=matched_count(truth,found,4.)
                                shared=matched_count(teacher,found,2.)
                                stats[:8]+=[hits,len(truth),len(found),int(hits==len(truth)==len(found)),
                                            shared,len(teacher),int(shared==len(teacher)==len(found)),1]
                            stats[8:]+=[int(len(masks[0])>=2 and all(len(ms)==len(masks[0]) for ms in masks)),1]
                            pos=[np.array([np.argwhere(m).mean(0) for m in group]).reshape(-1,2) for group in masks]
                            for d in (0,1):
                                frame=4*d;ref=samples[a][s,q,t,d,w]
                                row=geometry(masks[frame],pos[frame],film['track_masks'][w,frame],ref['tr'])
                                x=pair_features(pos,d,row['pair'])[0]
                                if j==0:
                                    for field in ('pair','n','anchor','ov','area'):
                                        np.testing.assert_array_equal(row[field],ref[field])
                                    np.testing.assert_allclose(x,ref['single_forecast'][0],rtol=1e-6,atol=1e-6)
                                edge=heads[s](torch.from_numpy(x)).numpy()>(strong_cuts[s] if a else 0.)
                                hit=correct(row,edge)
                                flags[a,s,q,j]&=[hit,hit or outcome(row)=='possible']
    return flags,measurements


def evaluate(root,panel,pool):
    n=64 if panel==572 else 96
    jobs=[pool.submit(scene,root,panel,c,k) for c in range(4) for k in range(n//4)]
    rows=[j.result() for j in jobs]
    valid=np.array([row is not None for row in rows])
    flags=np.stack([row[0] if row is not None else np.zeros((2,2,2,4,2),bool) for row in rows])
    if n==96:
        with np.load(root.parent/'native-forecast-groups'/f'{panel}-layouts.npz') as old:
            np.testing.assert_array_equal(flags[valid,0,:,:,0,0],old['complete'][valid,:,:,0])
        with np.load(root.parent/'native-strong-calibration'/f'{panel}-thresholds.npz') as old:
            for s,cut in enumerate(readers(root.parent)[1]):
                j,=np.flatnonzero(old['grid']==cut)
                np.testing.assert_array_equal(flags[valid,1,s,:,0,0],old['complete'][:,s,:,j][valid])
    totals=flags.sum(0)
    differences=np.stack([flags[...,1,:].astype(int)-flags[...,arm,:] for arm in (0,2,3)],axis=-2)
    idx=np.random.default_rng(panel).integers(n,size=(10000,n))
    # Bootstrap only the registered independent primary comparison.
    strong=differences[:,1,:,1,:,0]
    low,high=np.quantile(strong[idx].sum(1),[.025,.975],axis=0)
    gain=differences.sum(0)
    retention=min(gain[0,:,:,0,0].min(),gain[1,:,0,0,0].min())
    out=dict(verified=int(valid.sum()),axes=['strength','seed','paint','reader','metric'],
             models=['incumbent',*ARMS],metrics=['complete','attainable'],totals=totals.tolist(),
             gains=gain.tolist(),gain_controls=['incumbent','self','opposite'],
             strong_prominent_lower=low.tolist(),strong_prominent_upper=high.tolist())
    if n==64:
        out['qualifies']=bool(valid.sum()>=61 and (totals[1,:,:,1,0]>=48).all()
                              and (strong.sum(0)>=3).all() and (low>0).all() and retention>=-2)
        out['weak_absolute']=bool((totals[0,:,:,1,0]>=48).all())
    raw=np.stack([row[1] for row in rows if row is not None])
    def rate(num,den):
        return raw[...,num]/raw[...,den].clip(1)
    rates=np.stack([rate(0,1),rate(0,2),rate(3,7),rate(4,5),rate(4,2),rate(6,7),rate(8,9)],axis=-1)
    complete=np.stack([raw[...,3]==raw[...,7],raw[...,6]==raw[...,7]],axis=-1)
    detail=dict(verified=int(valid.sum()),axes=['strength','seed','paint','reader','metric'],
                rate_metrics=['physical_recall','physical_precision','physical_frame_exact',
                              'teacher_recall','teacher_precision','teacher_frame_exact','track_available'],
                rates=rates.mean(0).tolist(),complete_metrics=['physical_all_frames','teacher_all_frames'],
                complete_layouts=complete.sum(0).tolist())
    (root/f'{panel}-markers.json').write_text(json.dumps(detail,indent=2)+'\n')
    np.savez_compressed(root/f'{panel}-layouts.npz',valid=valid,flags=flags,marker_counts=raw)
    (root/f'{panel}.json').write_text(json.dumps(out,indent=2)+'\n')
    return out


def assess(root):
    with ProcessPoolExecutor(12) as pool:
        studies=[evaluate(root,n,pool) for n in (509,511)]
        total=np.array([v['totals'] for v in studies])
        gain=np.array([v['gains'] for v in studies])
        primary=gain[:,1,:,1,:,0]
        gate=bool(min(v['verified'] for v in studies)>=90 and (total[:,1,:,1,1,0]>=76).all()
                  and (primary>=0).all() and (primary.mean(0)>=4).all()
                  and (gain[:,1,:,1,0,1].mean(0)>=3).all()
                  and (gain[:,0,:,:,0,0]>=-2).all() and (gain[:,1,:,0,0,0]>=-2).all())
        (root/'training.json').write_text(json.dumps(dict(qualifies=gate),indent=2)+'\n')
        if gate:
            jobs=[pool.submit(gather,root.parent,572,c,f,strong) for c,f,strong in np.ndindex(4,2,2)]
            for job in jobs:job.result()
            evaluate(root,572,pool)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();assess(a.root)
