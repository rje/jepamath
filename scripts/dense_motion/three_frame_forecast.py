"""Estimate the intact pair vector from three registered ordinary RGB frames."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from dense_motion.constant_area_fit import PairReader
from dense_motion.group_consistency import correct
from dense_motion.initial_scale_confirmation import multiscale
from dense_motion.localized_probes import read
from dense_motion.motion_evidence_held import changed_masks, locations, window
from dense_motion.native_forecast_groups import banks, pair_features, rows_for
from dense_motion.native_motion_forecast import setup
from dense_motion.native_strong_separation import gather
from dense_motion.sideways_contact_transfer import coatings, render, settings


@lru_cache(maxsize=1)
def heads(home):
    models = []
    for s in (0, 1):
        net = PairReader()
        net.load_state_dict(torch.load(home/'native-forecast-groups/results'/f'{s}-forecast.pt',
                                       weights_only=True, map_location='cpu'))
        models.append(net.eval())
    return models


@torch.inference_mode()
def scene(root, panel, c, rank):
    home = root.parent
    ident = panel*1000000 + c*200000 + rank*1000
    file = banks(root, panel)/f'{ident}.pkl.gz'
    if not file.exists():
        assert file.with_name(f'{ident}.rejected').exists()
        return None
    rows = rows_for(file)
    if rows is None:
        return None
    blob = read(file)
    native, _ = setup(home)
    models = heads(home)
    reserved = panel == 560
    n = 3+(rank//4+c)%2
    paint = settings(101+c, rank, n, reserved)
    flags = np.ones((2, 2, 2), bool)
    for q, coat in enumerate(coatings(ident, c, rank, reserved)):
        for turn in (0, 1):
            film = render(ident,c,rank,n,paint,coat,sign=turn,early_rotation=True)
            frames = film['movies'].reshape(-1, 128, 128, 3)
            assert hashlib.sha256(frames[0].tobytes()).hexdigest() == blob['starts'][q]
            obs = torch.from_numpy(frames)
            keep = window(film)
            for s, (net, cut, _) in enumerate(native):
                use = blob['scale_choices'][s,q][0]
                heat = multiscale(net, obs) if use else net(obs)[:,0].sigmoid().numpy()
                positions = []
                for im, hm in zip(frames, heat):
                    marks = locations(hm, keep, 'centroid', cut)
                    masks = changed_masks(im, film['empty'], keep, marks)
                    positions.append(np.array([np.argwhere(mask).mean(0) for mask in masks]).reshape(-1,2))
                for w in range(len(film['movies'])):
                    clip = positions[5*w:5*w+5]
                    for d in (0, 1):
                        row = rows[s,q,turn,d,w]
                        old, late = pair_features(clip,d,row['pair'])
                        for actual, saved in zip((old,late), row['single_forecast']):
                            np.testing.assert_allclose(actual, saved, rtol=1e-6, atol=1e-6)
                        new, _ = pair_features(clip,d,row['pair'],integrate=True)
                        for a, feat in enumerate((old,new)):
                            edges = models[s](torch.from_numpy(feat)).numpy()>0
                            flags[a,s,q] &= correct(row,edges)
    return flags


def evaluate(root,panel,pool):
    n = 64 if panel == 560 else 96
    futures = [pool.submit(scene,root,panel,c,k) for c in range(4) for k in range(n//4)]
    results = [f.result() for f in futures]
    verified = sum(v is not None for v in results)
    flags = np.stack([v if v is not None else np.zeros((2,2,2),bool) for v in results])
    if n == 96:
        with np.load(root.parent/'native-forecast-groups'/f'{panel}-layouts.npz') as saved:
            np.testing.assert_array_equal(flags[:,0],saved['complete'][...,0])
    diff = flags[:,1].astype(int) - flags[:,0]
    idx = np.random.default_rng(panel).integers(n,size=(10000,n))
    low, high = np.quantile(diff[idx].sum(1),[.025,.975],axis=0)
    counts = flags.sum(0)
    minimum = counts[1] if n == 64 else counts[1,:,1]
    gate = (verified >= (61 if n == 64 else 90) and (minimum >= 48).all()
            and (diff.sum(0)[:,1]>=6).all() and (low[:,1]>0).all())
    summary = dict(panel=panel, verified=verified, layouts=n, axes=['observer','seed','coating'],
                   observers=['frame_three','three_intact_frames'], complete=counts.tolist(),
                   gains=diff.sum(0).tolist(), lower=low.tolist(), upper=high.tolist(), qualifies=bool(gate))
    np.savez_compressed(root/f'{panel}-layouts.npz', complete=flags)
    (root/f'{panel}.json').write_text(json.dumps(summary,indent=2)+'\n')
    return gate


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    args=p.parse_args()
    with ProcessPoolExecutor(10) as pool:
        passed=[evaluate(args.root,n,pool) for n in (509,511)]
        if all(passed):
            jobs=[pool.submit(gather,args.root.parent,560,c,f,False) for c,f in np.ndindex(4,2)]
            for job in jobs:
                job.result()
            evaluate(args.root,560,pool)
