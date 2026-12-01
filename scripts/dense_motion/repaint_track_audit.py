"""Measure weak tracking identity and centroid error on fixed student regions."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch

from dense_motion.expected_motion_groups import describe
from dense_motion.group_consistency import correct
from dense_motion.initial_scale_confirmation import multiscale
from dense_motion.localized_probes import read
from dense_motion.motion_evidence_held import changed_masks, locations, window
from dense_motion.native_forecast_groups import pair_features, rows_for
from dense_motion.native_marker_recovery import readers
from dense_motion.native_motion_forecast import setup
from dense_motion.repaint_center_data import center
from dense_motion.repaint_student_score import students
from dense_motion.sideways_contact_transfer import coatings, render, settings


def physical_order(masks, caps):
    if len(masks) != len(caps):
        return None
    y, x = np.stack([center(cap) for cap in caps]).T
    hits = masks[:, y, x]
    if not (hits.sum(1) == 1).all() or not (hits.sum(0) == 1).all():
        return None
    return hits.argmax(0)


def switches(positions, orders):
    # Track detections starting in their original region order, exactly as at inference.
    last = positions[0]
    for j, pos in enumerate(positions[1:], 1):
        _, perm = linear_sum_assignment(((last[:, None]-pos[None, :])**2).sum(-1))
        if not np.array_equal(perm[orders[0]], orders[j]):
            return True
        last = pos[perm]
    return False


def override(tracks, pairs, order):
    physical_pairs = np.argsort(order)[pairs]
    x = describe(tracks[None, None], physical_pairs)[0][0, 0]
    x[:, -1] = 1
    return x


@torch.inference_mode()
def scene(root, panel, cell, rank):
    home = root.parent
    ident = panel*1000000 + cell*200000 + rank*1000
    f = home/'repaint-weak-grouping'/str(panel)/f'{ident}.pkl.gz'
    if not f.exists():
        assert f.with_suffix('.rejected').exists()
        return None
    rows = rows_for(f)
    original = read(home/f'native-early-rotation-{panel}'/f.name)
    detectors, _ = setup(home)
    fitted = students(home/'native-repaint-student')
    heads, _ = readers(home)
    exact = np.ones((2, 2, 3), bool)
    stats = np.zeros((2, 2, 3), int)
    n = 3+(rank//4+cell)%2
    reserved = panel == 572
    paint = settings(101+cell, rank, n, reserved)
    for q, coat in enumerate(coatings(ident, cell, rank, reserved)):
        for turn in (0, 1):
            film = render(ident, cell, rank, n, paint, coat, sign=turn, early_rotation=True, strength=.48)
            keep = window(film)
            frames = torch.from_numpy(film['movies'].reshape(-1,128,128,3))
            for seed, (_, cut, _) in enumerate(detectors):
                net = fitted[seed][0]
                heat = multiscale(net, frames) if original['scale_choices'][seed,q][0] else net(frames)[:,0].sigmoid().numpy()
                for w, (clip, caps) in enumerate(zip(film['movies'],film['track_masks'])):
                    masks = [changed_masks(im,film['empty'],keep,locations(h,keep,'centroid',cut))
                             for im,h in zip(clip,heat[5*w:5*w+5])]
                    pos = [np.array([np.argwhere(m).mean(0) for m in ms]).reshape(-1,2) for ms in masks]
                    orders = [physical_order(ms,cs) for ms,cs in zip(masks,caps)]
                    eligible = all(order is not None for order in orders)
                    swapped = eligible and switches(pos, orders)
                    stats[seed,q] += [1, eligible, swapped]
                    if eligible:
                        ordered = np.stack([p[o] for p,o in zip(pos,orders)])
                        centers = np.array([[np.argwhere(cap).mean(0) for cap in c] for c in caps])
                    for d in (0,1):
                        row = rows[seed,q,turn,d,w]
                        pairs = row['pair']
                        x = row['single_forecast'][0]
                        np.testing.assert_allclose(pair_features(pos,d,pairs)[0],x,rtol=1e-6,atol=1e-6)
                        same, corrected = x, x
                        if eligible:
                            same = override(ordered,pairs,orders[4*d])
                            corrected = override(centers,pairs,orders[4*d])
                            if not swapped:
                                np.testing.assert_allclose(same,x,rtol=1e-6,atol=1e-6)
                        for a, features in enumerate((x,same,corrected)):
                            edges = heads[seed](torch.from_numpy(features)).numpy()>0
                            exact[seed,q,a] &= correct(row,edges)
    return exact,stats


def audit(root, panel):
    n = 64 if panel == 572 else 96
    with ProcessPoolExecutor(8) as pool:
        jobs = [pool.submit(scene,root,panel,*divmod(i,n//4)) for i in range(n)]
        result = [job.result() for job in jobs]
    flags = np.stack([np.zeros((2,2,3),bool) if r is None else r[0] for r in result])
    stats = sum(r[1] for r in result if r is not None)
    with np.load(root.parent/'repaint-weak-grouping'/f'{panel}-layouts.npz') as old:
        np.testing.assert_array_equal(old['flags'][...,0],flags[...,0])
    delta = np.diff(flags.astype(int),axis=-1)
    boot = np.random.default_rng(panel).integers(n,size=(10000,n))
    lo,hi = np.quantile(delta[boot].sum(1),[.025,.975],axis=0)
    report = dict(verified=sum(r is not None for r in result), axes=['seed','paint','method'],
                  methods=['original','physical_correspondence','physical_centroids_and_correspondence'],
                  complete=flags.sum(0).tolist(), successive_gains=delta.sum(0).tolist(),
                  lower=lo.tolist(), upper=hi.tolist(), counts=stats.tolist(),
                  count_order=['movies','eligible_movies','movies_with_identity_swaps'])
    np.savez_compressed(root/f'{panel}-layouts.npz',flags=flags)
    (root/f'{panel}.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('panel',type=int,choices=(509,511,572))
    args=parser.parse_args()
    audit(args.root,args.panel)
