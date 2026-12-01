"""Read object groups from one five-frame movie with its calibrated empty-tray view."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.ndimage import label

from dense_motion.initial_scale_confirmation import choose, multiscale
from dense_motion.motion_evidence_held import changed_masks, locations
from dense_motion.native_forecast_groups import pair_features
from dense_motion.native_marker_recovery import nearby_pairs, readers
from dense_motion.native_motion_forecast import setup
from dense_motion.repaint_corridor_evidence import evidence
from dense_motion.repaint_extra_links import forest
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
def endpoint_features(centers,weighted,contrast):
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
def measure(home, clip, empty, keep, seed):
    return endpoint_features(*observe(home,clip,empty,keep,seed))


def final_to_initial(centers):
    if any(len(pos)!=len(centers[0]) for pos in centers):
        return None
    order=np.arange(len(centers[0]))
    for left,right in zip(centers[:-1],centers[1:]):
        cost=((left[order][:,None]-right[None,:])**2).sum(-1)
        _,order=linear_sum_assignment(cost)
    return np.argsort(order)


def persistent_body_links(centers, contrast, keep):
    """Pairs whose tracked centers share one observed foreground component at every pose."""
    n = len(centers[0])
    pairs = np.transpose(np.triu_indices(n, 1))
    if not len(pairs) or any(len(points) != n for points in centers):
        return np.empty((0, 2), dtype=int)
    order = np.arange(n)
    same = np.ones(len(pairs), bool)
    for t, (points, delta) in enumerate(zip(centers, contrast, strict=True)):
        if t:
            cost = ((centers[t-1][order, None] - points[None, :]) ** 2).sum(-1)
            _, order = linear_sum_assignment(cost)
        ids, _ = label((delta > 10) & keep, np.ones((3, 3)))
        xy = np.rint(points[order]).astype(int)
        region = ids[xy[:, 0], xy[:, 1]]
        left, right = region[pairs].T
        same &= (left > 0) & (left == right)
    return pairs[same]


@torch.inference_mode()
def predict_tracked(home,clip,empty,keep,seed,banks,pixel_arm=None,pixel_study='repaint-forecast-pixels',whole_bodies=False):
    """Single ordinary movie with the material-ranked forest and frozen movement reader."""
    centers,weighted,contrast=observe(home,clip,empty,keep,seed)
    tracks=final_to_initial(centers)
    material=trained(home/'repaint-folded-teaching',banks,seed,'material')
    movement=readers(home)[0][seed]
    answers=[]
    for d,row in enumerate(endpoint_features(centers,weighted,contrast)):
        n=len(row['centers'])
        if d==1 and tracks is not None:
            group=initial[tracks]
            pairs=np.transpose(np.triu_indices(n,1))
            edges=pairs[group[pairs[:,0]]==group[pairs[:,1]]]
            origin='tracked_initial_groups'
        else:
            x=torch.from_numpy(row['prior_x'])
            logits=np.mean([net(x).numpy() for net in material],axis=0)
            possible=forest(n,row['pair'],np.argsort(-logits,kind='stable'))
            movement_logits=movement(torch.from_numpy(row['x'])).numpy()
            if pixel_arm and d==0:
                from dense_motion.repaint_forecast_pixels import encoded
                from dense_motion.repaint_pixel_fit import fitted,predictions
                raw,visible=encoded(clip,empty,centers,row['pair'])
                movement_logits=np.mean([predictions(fitted(home/pixel_study,p,seed,pixel_arm),
                    raw,movement_logits,visible) for p in banks],axis=0)
            moves_together=movement_logits>0
            edges=row['pair'][possible & moves_together]
            if whole_bodies and d==0:
                edges=np.unique(np.concatenate((edges,persistent_body_links(centers,contrast,keep))),axis=0)
            _,group=components(n,edges)
            origin='initial_groups' if d==0 else 'endpoint_fallback'
        if d==0:
            initial=group
        answers.append(dict(count=len(set(group)),region_groups=group.tolist(),
                            row_column_centers=row['centers'].tolist(),joined_pairs=edges.tolist(),
                            source=origin))
    return answers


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
    p.add_argument('--rule',choices=('paired-heads','tracked-forest'),default='paired-heads')
    p.add_argument('--whole-bodies',action='store_true',help='Also join regions sharing a foreground component in every tracked pose')
    p.add_argument('--pixel-arm',choices=('movie','static','wrong','calibration','replay'),help='Optional trained movement correction for the tracked forest')
    p.add_argument('--pixel-study',choices=('repaint-forecast-pixels','repaint-pixel-scale'),default='repaint-forecast-pixels')
    a=p.parse_args()
    if a.pixel_arm=='replay' and a.pixel_study!='repaint-pixel-scale':p.error('Replay weights belong to the data-scale study')
    if a.whole_bodies and a.rule!='tracked-forest':p.error('--whole-bodies requires --rule tracked-forest')
    if a.pixel_arm and a.rule!='tracked-forest':p.error('--pixel-arm requires --rule tracked-forest')
    torch.set_num_threads(1)
    with np.load(a.movie) as z:
        args=(a.home,z['clip'],z['empty'],z['keep'],a.seed,tuple(a.trained_on))
        answer=predict_tracked(*args,pixel_arm=a.pixel_arm,pixel_study=a.pixel_study,whole_bodies=a.whole_bodies) if a.rule=='tracked-forest' else predict(*args)
        print(json.dumps(answer))
