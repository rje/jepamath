"""Read object groups from one five-frame movie with its calibrated empty-tray view."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from dense_motion.initial_scale_confirmation import choose, multiscale
from dense_motion.motion_evidence_held import changed_masks, locations
from dense_motion.native_forecast_groups import pair_features
from dense_motion.native_marker_recovery import nearby_pairs
from dense_motion.native_motion_forecast import setup
from dense_motion.repaint_corridor_evidence import evidence
from dense_motion.repaint_filmed_neighbors import features
from dense_motion.repaint_folded_transfer import trained
from dense_motion.repaint_split_ranking import weighted_points
from dense_motion.repaint_student_score import students
from dense_motion.two_weak_probes import components


@torch.inference_mode()
def regions(home, clip, empty, keep, seed):
    if clip.dtype != np.uint8 or clip.shape != (5,128,128,3):
        raise ValueError('Expected five 128 by 128 RGB uint8 frames')
    if empty.dtype != np.uint8 or empty.shape != clip.shape[1:]:
        raise ValueError('Empty tray must be an RGB reference in the same pixel coordinates')
    if keep.shape != (128,128) or keep.dtype != bool:
        raise ValueError('Expected the 128 by 128 calibrated tray window')
    frames=torch.from_numpy(clip)
    selectors,limits=setup(home)
    selector,cut,_=selectors[seed]
    scaled,_=choose(selector,cut,frames[0],empty,keep,seed,limits)
    net=students(home/'native-repaint-student')[seed][0]
    heat=multiscale(net,frames) if scaled else net(frames)[:,0].sigmoid().numpy()
    masks=[changed_masks(im,empty,keep,locations(h,keep,'centroid',cut)) for im,h in zip(clip,heat,strict=True)]
    contrast=np.abs(clip.astype(np.int16)-empty).max(-1)
    return masks,contrast


@torch.inference_mode()
def observe(home, clip, empty, keep, seed):
    masks,contrast=regions(home,clip,empty,keep,seed)
    centers,weighted=zip(*(weighted_points(m,delta) for m,delta in zip(masks,contrast,strict=True)))
    return centers,weighted,contrast


@torch.inference_mode()
def measure(home, clip, empty, keep, seed):
    centers,weighted,contrast=observe(home,clip,empty,keep,seed)
    out=[]
    for d,f in enumerate((0,4)):
        pos=centers[f]
        pair=nearby_pairs(pos)
        x=pair_features(centers,d,pair)[0]
        x[:,1:9]=pair_features(weighted,d,pair,match_positions=centers)[0][:,1:9]
        _,color=evidence(pos,pair,contrast[f])
        spatial=features(dict(x=x,pair=pair))
        out.append(dict(centers=pos,pair=pair,x=x,prior_x=np.column_stack((spatial,color[:,:2]/255)).astype('f')))
    return out


@torch.inference_mode()
def predict(home, clip, empty, keep, seed, banks):
    root=home/'repaint-folded-teaching'
    out=[]
    for row in measure(home,clip,empty,keep,seed):
        decisions=[]
        for name,key in (('material','prior_x'),('movement','x')):
            x=torch.from_numpy(row[key])
            logits=np.mean([net(x).numpy() for net in trained(root,banks,seed,name)],axis=0)
            decisions.append(logits>0)
        edges=row['pair'][decisions[0]&decisions[1]]
        count,group=components(len(row['centers']),edges)
        out.append(dict(count=int(count),region_groups=group.tolist(),row_column_centers=row['centers'].tolist(),
                        joined_pairs=edges.tolist()))
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('home',type=Path)
    p.add_argument('movie',type=Path,help='NPZ with clip, empty and keep')
    p.add_argument('--seed',type=int,choices=(0,1),required=True)
    p.add_argument('--trained-on',type=int,choices=(612,614),nargs='+',required=True)
    a=p.parse_args()
    torch.set_num_threads(1)
    with np.load(a.movie) as z:
        print(json.dumps(predict(a.home,z['clip'],z['empty'],z['keep'],a.seed,tuple(a.trained_on))))
