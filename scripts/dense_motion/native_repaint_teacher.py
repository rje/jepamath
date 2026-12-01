"""Test aligned counterfactual repaint views as a source of native visual markers."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
import torch
from dense_motion.group_consistency import correct
from dense_motion.initial_scale_confirmation import multiscale
from dense_motion.localized_probes import read
from dense_motion.motion_evidence_held import locations, changed_masks, window
from dense_motion.native_forecast_groups import pair_features, rows_for
from dense_motion.native_marker_recovery import geometry, readers
from dense_motion.native_motion_forecast import setup
from dense_motion.passive_proposal_ceiling import outcome
from dense_motion.repaint_center_data import center
from dense_motion.sideways_contact_transfer import coatings, render, settings


@torch.inference_mode()
def scene(root,panel,c,k):
    home=root.parent
    ident=panel*1000000+c*200000+k*1000
    f=home/f'native-strong-rotation-{panel}'/f'{ident}.pkl.gz'
    if not f.is_file():
        assert f.with_name(f'{ident}.rejected').is_file()
        return None
    rows=rows_for(f)
    if rows is None:return None
    blob=read(f)
    n=3+(k//4+c)%2
    paint=settings(101+c,k,n,False)
    films={(q,t):render(ident,c,k,n,paint,coat,sign=t,early_rotation=True,strength=.96)
           for q,coat in enumerate(coatings(ident,c,k,False)) for t in (0,1)}
    detectors,_=setup(home);heads,cutoffs=readers(home)
    exact=np.ones((2,4,2),bool);coverage=np.zeros((2,2,3),int);max_offset=0
    for t in (0,1):
        cap_centers=[np.array([center(mask) for mask in films[q,t]['track_masks'].reshape(-1,128,128)])
                     for q in (0,1)]
        max_offset=max(max_offset,int(np.abs(cap_centers[0]-cap_centers[1]).max()))
    for s,(det,cut,_) in enumerate(detectors):
        marks={}
        for (q,t),film in films.items():
            rgb=film['movies'].reshape(-1,128,128,3);tensor=torch.from_numpy(rgb);keep=window(film)
            heat=multiscale(det,tensor) if blob['scale_choices'][s,q][0] else det(tensor)[:,0].sigmoid().numpy()
            marks[q,t]=[locations(hm,keep,'centroid',cut) for hm in heat]
        for t in (0,1):
            for arm,(q,source,observed_t) in enumerate(((0,0,t),(1,1,t),(1,0,t),(1,0,1-t))):
                film=films[q,t];keep=window(film)
                for w,clip in enumerate(film['movies']):
                    pts=marks[source,observed_t][w*5:w*5+5]
                    if arm==2:
                        for coat in (0,1):
                            target=films[coat,t]['track_masks'][w]
                            for layer,found in zip(target,pts):
                                ref=np.array([center(m) for m in layer])
                                coverage[s,coat,2]+=len(layer)
                                if not len(found):continue
                                coverage[s,coat,1]+=(cdist(ref,found).min(1)<=4).sum()
                                ij=np.rint(found).astype(int)
                                coverage[s,coat,0]+=layer[:,ij[:,0],ij[:,1]].any(1).sum()
                    masks=[changed_masks(im,film['empty'],keep,xy) for im,xy in zip(clip,pts)]
                    pos=[np.array([np.argwhere(v).mean(0) for v in group]).reshape(-1,2) for group in masks]
                    for d in (0,1):
                        ref=rows[s,q,t,d,w];frame=4*d
                        row=geometry(masks[frame],pos[frame],film['track_masks'][w,frame],ref['tr'])
                        x=pair_features(pos,d,row['pair'])[0]
                        if arm<2:
                            np.testing.assert_array_equal(row['pair'],ref['pair'])
                            np.testing.assert_allclose(x,ref['single_forecast'][0],rtol=1e-6,atol=1e-6)
                        edge=heads[s](torch.from_numpy(x)).numpy()>cutoffs[s]
                        hit=correct(row,edge)
                        exact[s,arm]&=[hit,hit or outcome(row)=='possible']
    return exact,coverage,max_offset


def evaluate(root,panel,pool):
    jobs=[pool.submit(scene,root,panel,c,k) for c in range(4) for k in range(24)]
    records=[j.result() for j in jobs]
    flags=np.zeros((96,2,4,2),bool);valid=np.zeros(96,bool);coverage=np.zeros((2,2,3),int)
    offsets=[]
    for i,v in enumerate(records):
        if v is None:continue
        flags[i]=v[0];offsets.append(v[2]);valid[i]=v[2]<=1
        if valid[i]:coverage+=v[1]
    with np.load(root.parent/'native-strong-calibration'/f'{panel}-thresholds.npz') as ref:
        for s,cut in enumerate(readers(root.parent)[1]):
            j,=np.flatnonzero(ref['grid']==cut)
            np.testing.assert_array_equal(flags[:,s,:2,0],ref['complete'][:,s,:,j])
    flags[~valid]=False
    delta=flags[:,:,2].astype(int)-flags[:,:,1]
    vs_wrong=flags[:,:,2,0].astype(int)-flags[:,:,3,0]
    idx=np.random.default_rng(panel).integers(96,size=(10000,96))
    low,high=np.quantile(delta[idx].sum(1),[.025,.975],axis=0)
    gain=delta.sum(0)
    frac=coverage[:,:,1]/coverage[:,:,2].clip(1)
    passed=bool(valid.sum()>=90 and (gain>=5).all() and (low[:,0]>0).all()
                and (vs_wrong.sum(0)>=5).all() and (frac>=.95).all())
    report=dict(verified=int(valid.sum()),max_center_offset=max(offsets,default=None),
                arms=['tray','prominent','aligned_tray_markers','opposite_turn_markers'],
                metrics=['complete','attainable'],totals=flags.sum(0).tolist(),
                gains=gain.tolist(),lower=low.tolist(),upper=high.tolist(),gain_vs_wrong=vs_wrong.sum(0).tolist(),
                coverage_fields=['inside_footprint','within_four_pixels','caps'],coverage=coverage.tolist(),
                qualifies=passed)
    (root/f'{panel}.json').write_text(json.dumps(report,indent=2)+'\n')
    np.savez_compressed(root/f'{panel}-layouts.npz',valid=valid,flags=flags)
    return passed


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path)
    a=p.parse_args()
    with ProcessPoolExecutor(12) as pool:
        result=[evaluate(a.root,n,pool) for n in (509,511)]
    (a.root/'training.json').write_text(json.dumps(dict(qualifies=all(result)))+'\n')
