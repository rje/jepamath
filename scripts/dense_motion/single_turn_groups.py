"""Learn physical joins from one observed turn, with and without other pairs' motion."""
import argparse
import hashlib
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from dense_motion.constant_area_fit import PairReader, train

LOCK = 'single-turn-groups-lock.json'
ARMS = [('context', 'x', 'y'), ('local', 'distance', 'y'), ('shifted', 'x', 'shift')]


def describe(tracks, pairs):
    rel = (tracks[..., pairs[:, 0], :] - tracks[..., pairs[:, 1], :]) / 2.
    start = rel[:, :, :1]
    length = np.linalg.norm(start, axis=-1)
    unit = start / length[..., None]
    normal = unit[..., ::-1] * [-1, 1]
    along = (rel[:, :, 1:] * unit).sum(-1)
    across = (rel[:, :, 1:] * normal).sum(-1)
    angles = np.arctan2(across, along)
    median = np.stack([np.median(np.delete(angles, k, axis=-1), axis=-1)
                       for k in range(len(pairs))], axis=-1)
    projected = np.stack([along - length, across, length * (np.cos(median) - 1),
                          length * np.sin(median)], axis=-1)
    initial = np.moveaxis(length, 2, -1)
    def pack(data):
        by_pair = data.swapaxes(2, 3)
        return np.concatenate([initial, by_pair.reshape(*initial.shape[:3], 16)], axis=-1).astype('f')
    context = pack(projected)
    projected[..., 2:] = 0
    return context, pack(projected)


def data(path):
    with np.load(path) as d:
        tracks, ref = d['tracks'], d['membership']
    pairs = np.array(list(itertools.combinations(range(ref.shape[-1]), 2)))
    x, local = describe(tracks, pairs)
    y = ref[:, pairs[:, 0]] == ref[:, pairs[:, 1]]
    return x, local, y, pairs, ref


def folder(root, panel):
    return root.parent / 'single-movie-identifiability' / str(panel)


def prepare(root):
    blocks = []
    ranges = []
    size = 0
    for panel in (509, 511):
        files = sorted(folder(root, panel).glob('*.npz'))
        assert len(files) == 96
        for f in files:
            x, local, y, _, _ = data(f)
            cell, rank = map(int, f.stem.split('-'))
            shifted = y.copy()
            for k in range(y.shape[1]):
                delta = np.random.default_rng([538, panel, cell, rank, k]).integers(1, len(y))
                shifted[:, k] = np.roll(y[:, k], delta)
            count = y.size * 2
            blocks.append((x.reshape(count, 17), local.reshape(count, 17),
                           np.tile(y.ravel(), 2), np.tile(shifted.ravel(), 2)))
            ranges.append(np.arange(size, size + count))
            size += count
    x, local, y, shift = map(np.concatenate, zip(*blocks))
    counts = np.array([len(v) for v in ranges])
    table = np.stack([np.pad(v, (0, counts.max() - len(v))) for v in ranges])
    assert np.isfinite(x).all() and y.shape == shift.shape and (y != shift).sum() > size // 3
    upload = root / 'upload'
    upload.mkdir(exist_ok=True)
    f = upload / 'training.npz'
    np.savez_compressed(f, x=x, distance=local, y=y.astype('f'), shift=shift.astype('f'), table=table, count=counts)
    Path(__file__).with_name(LOCK).write_text(json.dumps({f.name: hashlib.sha256(f.read_bytes()).hexdigest()}, indent=2)+'\n')
    (root / 'quality.json').write_text(json.dumps(dict(qualifies=True, layouts=len(ranges), pair_examples=size,
                                                        shifted_agreement=float((y==shift).mean())), indent=2)+'\n')


@torch.inference_mode()
def evaluate(root, panel):
    from dense_motion.two_weak_probes import components
    models=[]
    for s in (0, 1):
        group=[]
        for name, _, _ in ARMS:
            net=PairReader()
            net.load_state_dict(torch.load(root/'results'/f'{s}-{name}.pt',map_location='cpu',weights_only=True))
            group.append(net.eval())
        models.append(group)
    n=64 if panel==538 else 96
    files=sorted(folder(root,panel).glob('*.npz'))
    scores=np.zeros((n,2,3,3),bool)
    for i,f in enumerate(files):
        x,local,y,pairs,ref=data(f)
        for s,models_s in enumerate(models):
            for a,net in enumerate(models_s):
                pred=net(torch.from_numpy(local if a==1 else x)).numpy()>0
                for t in (0,1):
                    matches=[]
                    for v,row in zip(pred[t],ref,strict=True):
                        _,ids=components(len(row),pairs[v])
                        matches.append(np.array_equal(ids[:,None]==ids,row[:,None]==row))
                    scores[i,s,a,t]=all(matches)
                scores[i,s,a,2]=scores[i,s,a,:2].all()
    np.savez_compressed(root/f'{panel}-layouts.npz',scores=scores)
    return scores, len(files)


def assess(root):
    training=[];summary={};out=root/'training.json'
    for panel in (509,511):
        scores,n=evaluate(root,panel);assert n==96
        training.append(scores[...,2].astype(int))
        summary[panel]=scores.sum(0).tolist()
    rng=np.random.default_rng(538)
    boot=rng.integers(96,size=(2,10000,96))
    gate=True;comparisons={}
    for seed in (0,1):
        for control in (1,2):
            diff=[v[:,seed,0]-v[:,seed,control] for v in training]
            gain=[int(v.sum()) for v in diff]
            samples=(diff[0][boot[0]].sum(1)+diff[1][boot[1]].sum(1))/2
            ci=np.quantile(samples,[.025,.975])
            comparisons[f'{seed}_{control}']=dict(gains=gain,interval=ci.tolist())
            gate &= min(v[:,seed,0].sum() for v in training)>=48 and min(gain)>0 and np.mean(gain)>=6 and (control!=1 or ci[0]>0)
    out.write_text(json.dumps(dict(arm_order=[a[0] for a in ARMS],view_order=['first','second','both'],complete=summary,
                                   comparisons=comparisons,qualifies=bool(gate)),indent=2)+'\n')
    if not gate:return
    from dense_motion.single_movie_identifiability import measure
    dest=folder(root,538);dest.mkdir(exist_ok=True)
    with ProcessPoolExecutor(8) as pool:
        calls=[pool.submit(measure,dest.parent,538,c,r) for c in range(4) for r in range(16)]
        for f in calls:f.result()
    scores,n=evaluate(root,538);both=scores[...,2].astype(int)
    boot=rng.integers(64,size=(10000,64));gate=n>=61;comparisons={}
    for seed in (0,1):
        for control in (1,2):
            diff=both[:,seed,0]-both[:,seed,control]
            ci=np.quantile(diff[boot].sum(1),[.025,.975])
            comparisons[f'{seed}_{control}']=[int(diff.sum()),*ci.tolist()]
            gate &= both[:,seed,0].sum()>=48 and diff.sum()>=6 and ci[0]>0
    (root/'538.json').write_text(json.dumps(dict(verified=n,complete=scores.sum(0).tolist(),comparisons=comparisons,qualifies=bool(gate)),indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=('prepare','train','assess'))
    parser.add_argument('root',type=Path)
    parser.add_argument('out',type=Path,nargs='?')
    args=parser.parse_args()
    if args.mode=='prepare':prepare(args.root)
    elif args.mode=='train':train(args.root,args.out,lock=LOCK,arms=ARMS)
    else:assess(args.root)
