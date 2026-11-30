"""Evaluate local coordinates with the original ordinary-video tracker and pair identities."""
import argparse
import gzip
import json
import pickle
from pathlib import Path

import numpy as np
import torch

from dense_motion.motion_evidence_held import changed_masks, locations, pairs_from_masks, window
from dense_motion.precise_center_data import crops, mark_assignment
from dense_motion.precise_center_fit import LocalCenter
from dense_motion.rigid_track_tails import frame_info
from dense_motion.two_weak_probes import coatings, film, load_movies, networks, pair_up, score, settings

ARMS = ('native', 'marker', 'rounded', 'fractional')


def source(root, panel):
    return root.parent / ('two-weak-probes-501' if panel == 501 else 'precise-centers-506')


def read(path):
    with gzip.open(path, 'rb') as stream:
        return pickle.load(stream)


def tracks(pair, x, centers, offsets, d):
    mid = centers[0][pair].mean(1)
    native = mid[:, None, None] + 32 * x[:, :5, :2, :2]
    visible = x[:, :5, :2, 2] > 0
    indices = np.full(visible.shape, -1, dtype=np.int32)
    for t, points in enumerate(centers):
        if not len(points):
            continue
        same = (abs(native[:, t, :, None] - points) < .0001).all(-1)
        unique = visible[:, t] & (same.sum(-1) == 1)
        indices[:, t][unique] = offsets[t] + same.argmax(-1)[unique]
    order = slice(None, None, -1 if d else 1)
    return dict(pair=pair, pos=native[:, 4 if d else 0], native=native[:, order],
                ok=visible.all(2)[:, order], indices=indices[:, order])


@torch.inference_mode()
def cache(root, panel, c, fold):
    home = root.parent
    nets = networks(home)
    for p in sorted(source(root, panel).glob(f'{panel}*.pkl.gz')):
        dest = root / p.name
        ident = int(p.name.split('.')[0])
        cell, rem = divmod(ident-panel*1000000, 200000)
        rank = rem//1000
        if cell != c or rank%2 != fold or dest.exists():
            continue
        n = 3+(rank//4+c)%2
        paint = settings(c+101, rank, n, panel!=501)
        coats = coatings(ident, c, rank, panel!=501)
        previous = read(p)
        rows = {}
        pictures, origins, native, markers, physical, seed, coat_index = ([] for _ in range(7))
        opportunities = np.zeros((2,2),int)
        for q,j,t in np.ndindex(2,2,2):
            z = film(ident,c,rank,n,paint,coats[q],moving=j,sign=t)
            frames = z['movies'].reshape(-1,128,128,3)
            caps = z['track_masks'].reshape(len(frames),n,128,128)
            keep = window(z)
            for s,(mark,cut,_) in enumerate(nets):
                heat = mark(torch.from_numpy(frames))[:,0].sigmoid().numpy()
                masks, centers, offsets = [], [], []
                for im,h,truth in zip(frames,heat,caps):
                    spots = locations(h,keep,'centroid',cut)
                    regions = changed_masks(im,z['empty'],keep,spots)
                    masks.append(regions)
                    pts, owner = frame_info(regions,truth)
                    centers.append(pts)
                    offsets.append(len(pictures))
                    assigned = mark_assignment(spots,regions)
                    opportunities[s,q] += len(truth)
                    for i,(mu,origin,image) in enumerate(crops(im,z['empty'],regions)):
                        pictures.append(image)
                        origins.append(origin)
                        native.append(mu)
                        markers.append(assigned.get(i,mu))
                        physical.append(np.argwhere(truth[owner[i]]).mean(0) if owner[i]>=0 else [np.nan,np.nan])
                        seed.append(s)
                        coat_index.append(q)
                for d in (0,1):
                    order = np.arange(len(frames)).reshape(-1,5)[:,::(-1 if d else 1)]
                    view = z if not d else dict(z,movies=z['movies'][:,::-1].copy(),
                            departures=z['end_departures'],cap_masks=z['track_masks'][:,-1])
                    seq = [masks[i] for i in order.ravel()]
                    for w,(_,pairs,x,_,_,_,_) in enumerate(pairs_from_masks(view,seq,return_masks=True)):
                        pair = np.asarray(pairs,int).reshape(-1,2)
                        k = (s,q,j,t,d,w)
                        np.testing.assert_array_equal(previous[k]['pair'],pair)
                        x = np.asarray(x,np.float32).reshape(-1,9,4,3)
                        rows[k] = tracks(pair,x,[centers[i] for i in order[w]],
                                         [offsets[i] for i in order[w]],d)
        data = dict(x=np.asarray(pictures), origin=np.asarray(origins), native=np.asarray(native),
                    marker=np.asarray(markers), actual=np.asarray(physical), seed=np.asarray(seed),
                    coat=np.asarray(coat_index), rows=rows, opportunities=opportunities)
        tmp = dest.with_suffix('.tmp')
        with gzip.open(tmp,'wb',compresslevel=2) as f:
            pickle.dump(data,f,protocol=5)
        tmp.replace(dest)
        print(panel,c,rank,flush=True)


@torch.inference_mode()
def measure(root, panel, checkpoints):
    models = {}
    for s in (0,1):
        for arm in ARMS[2:]:
            model = LocalCenter()
            model.load_state_dict(torch.load(checkpoints/f'{s}-{arm}-8000.pt',map_location='cpu',weights_only=True))
            models[s,arm] = model.eval()
    base = load_movies(source(root,panel),panel)
    assert len(base) == (32 if panel==501 else 64)
    all_errors = []
    for ident,records in base:
        z = read(root/f'{ident}.pkl.gz')
        points = {arm:z[arm] for arm in ARMS[:2]}
        for arm in ARMS[2:]:
            pts = z['origin'].astype(float)
            for s in (0,1):
                select = np.flatnonzero(z['seed']==s)
                for chunk in np.array_split(select,(len(select)+255)//256):
                    pts[chunk] += models[s,arm](torch.from_numpy(z['x'][chunk])).numpy()
            points[arm] = pts
        for s,q in np.ndindex(2,2):
            take = (z['seed']==s)&(z['coat']==q)&np.isfinite(z['actual']).all(1)
            errors = [np.linalg.norm(points[arm][take]-z['actual'][take],axis=1).sum() for arm in ARMS]
            all_errors.append([ident,s,q,take.sum(),z['opportunities'][s,q],*errors])
        for arm in ARMS:
            ab = {}
            for k,v in z['rows'].items():
                idx = v['indices']
                coords = v['native'] if arm=='native' else np.where((idx>=0)[...,None], points[arm][idx],v['native'])
                ab[k] = dict(v,dist=np.linalg.norm(coords[:,:,0]-coords[:,:,1],axis=-1))
            for k,a in ab.items():
                s,q,j,t,d,w = k
                one,valid,two,matched = pair_up(a,ab[s,q,j,1-t,0,w])
                r = records[k]
                np.testing.assert_array_equal(valid,r['valid'])
                np.testing.assert_array_equal(matched,r['match'])
                if arm=='native':
                    np.testing.assert_allclose(one,r['single'],atol=1e-9)
                    np.testing.assert_allclose(two,r['paired'],atol=1e-9)
                r[arm] = one,two
    return base,np.asarray(all_errors)


def calibrate(root,results):
    panels,_ = measure(root,501,results)
    audit = dict(load_movies(root.parent/'rigid-track-tails',501))
    thresholds = {}
    for arm in ARMS:
        values = {(s,m):[] for s,m in np.ndindex(2,2)}
        for ident,records in panels:
            for k,r in records.items():
                s,_,j,*_ = k
                neg = r['known']&~r['target']&(r['y']==0) if j else np.ones(len(r['y']),bool)
                for m,(ok,stable) in enumerate((('valid','stable'),('match','both_stable'))):
                    values[s,m].extend(r[arm][m][neg&r[ok]&audit[ident][k][stable]])
        thresholds[arm] = {str(s):[float(np.quantile(values[s,m],.95,method='higher')) for m in (0,1)] for s in (0,1)}
    old = json.loads((root.parent/'witnessed-calibration-503/locked.json').read_text())['witnessed']
    for s in old:
        np.testing.assert_allclose(old[s],thresholds['native'][s],atol=1e-9)
    (root/'locked.json').write_text(json.dumps(thresholds,indent=2)+'\n')


def evaluate(root,results):
    cuts = json.loads((root/'locked.json').read_text())
    panels,errors = measure(root,506,results)
    np.save(root/'errors.npy',errors)
    with gzip.open(root/'fractional-motion.pkl.gz','wb',compresslevel=1) as f:
        pickle.dump({i:{k:r['fractional'] for k,r in records.items()} for i,records in panels},f,protocol=5)
    for arm in ARMS:
        for _,records in panels:
            for r in records.values():
                r['single'],r['paired'] = r[arm]
        dest = root/arm
        dest.mkdir(exist_ok=True)
        score(dest,506,panels,[cuts[arm]]*4)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('stage',choices=('cache','lock','evaluate'))
    p.add_argument('--panel',type=int,choices=(501,506))
    p.add_argument('--cell',type=int)
    p.add_argument('--fold',type=int)
    p.add_argument('--results',type=Path)
    a=p.parse_args()
    a.root.mkdir(parents=True,exist_ok=True)
    if a.stage=='cache':
        cache(a.root,a.panel,a.cell,a.fold)
    elif a.stage=='lock':
        calibrate(a.root,a.results)
    else:
        evaluate(a.root,a.results)
