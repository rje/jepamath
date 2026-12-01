"""Check a frozen one-movie grouping reader on the original moving cylinder lesson."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import label
import torch

from dense_motion.repaint_folded_predict import predict_tracked
from resize_lesson.render import build, Reject

METRICS = ('exact_members_and_count', 'count_only', 'region_coverage', 'foreground_count')


def stage(root, cell, rank, panel=640):
    ident = panel * 1000000 + 10000 * cell + rank
    path = root / f'{ident}.npz'
    rejected = path.with_suffix('.rejected')
    if path.exists() or rejected.exists():
        return
    try:
        data, meta, movies = build(ident, cell, True)
    except Reject as exc:
        rejected.write_text(str(exc))
        return
    clips = np.asarray(movies)[:, :, ::4]
    assert clips.shape == (8, 2, 5, 128, 128, 3)
    np.testing.assert_array_equal(clips[:, 0, 0], clips[:, 1, 0])
    assert meta['core'] >= 8
    gains = [np.square(r['r1']).sum() - np.square(r['r0']).sum() for r in meta['meta']]
    temporary = path.with_suffix('.tmp.npz')
    np.savez_compressed(temporary, clips=clips, empty=data['empty'],
                        keep=data['box'].repeat(8, 0).repeat(8, 1) & ~data['hopper'],
                        material_delta=gains, core=meta['core'], retries=json.dumps(meta['rejections']))
    temporary.replace(path)


def assess(frame, empty, keep, answer, count):
    foreground = (np.abs(frame.astype(np.int16) - empty).max(-1) > 10) & keep
    ids, _ = label(foreground, np.ones((3, 3)))
    visible = set(np.flatnonzero(np.bincount(ids.ravel())[1:] >= 3) + 1)
    assert len(visible) == count
    centers = np.rint(answer['row_column_centers']).astype(int).reshape(-1, 2)
    owners = ids[tuple(centers.T)]
    coverage = visible.issubset(owners.tolist())
    groups = answer['region_groups']
    assert len(groups) == len(owners) and len(set(groups)) == answer['count']
    exact = coverage and set(owners) == visible and len(set(zip(owners, groups, strict=True))) == count and answer['count'] == count
    return (exact, answer['count'] == count, coverage, len(visible) == count)


def score(root, path):
    torch.set_num_threads(1)
    dest = root / 'scored' / path.name
    if dest.exists():
        return
    output = np.zeros((8, 2, 2, 2, len(METRICS)), bool)
    counts = np.zeros(output.shape[:-1], int)
    with np.load(path) as z:
        clips, empty, keep = (z[k] for k in ('clips', 'empty', 'keep'))
    for k, arm, seed in np.ndindex(8, 2, 2):
        clip = clips[k, arm]
        answers = predict_tracked(root.parent, clip, empty, keep, seed, (612, 614), 'movie')
        for end, ans in enumerate(answers):
            output[k, arm, seed, end] = assess(clip[4*end], empty, keep, ans, 3+k//4)
            counts[k, arm, seed, end] = ans['count']
    tmp = dest.with_suffix('.tmp.npz')
    np.savez_compressed(tmp, hits=output, counts=counts)
    tmp.replace(dest)


def run(root, evaluate):
    root.mkdir(exist_ok=True)
    if evaluate:
        scale = json.loads((root.parent / 'repaint-pixel-scale/training.json').read_text())
        if scale['qualified']:
            raise ValueError('Independent folded confirmation has priority')
    with ProcessPoolExecutor(8) as pool:
        jobs = [pool.submit(stage, root, c, k) for c, k in np.ndindex(4, 8)]
        for job in jobs:
            job.result()
    paths = sorted(root.glob('[0-9]*.npz'))
    rejected = {p.stem:p.read_text() for p in root.glob('*.rejected')}
    assert len(paths) + len(rejected) == 32
    changes = []
    retries = Counter()
    for p in paths:
        with np.load(p) as z:
            changes.append(z['material_delta'])
            retries.update(json.loads(str(z['retries'])))
    quality = dict(attempted=32, admitted=len(paths), rejected=rejected, internal_retries=dict(retries))
    if changes:
        by_count = np.stack(changes).reshape(-1, 2, 4)
        quality['material_gain_by_count'] = (by_count > 0).mean((0, 2)).tolist()
        quality['material_loss_by_count'] = (by_count < 0).mean((0, 2)).tolist()
    (root/'quality.json').write_text(json.dumps(quality, indent=2)+'\n')
    if not evaluate or not paths:
        return
    (root/'scored').mkdir(exist_ok=True)
    with ProcessPoolExecutor(8) as pool:
        jobs = [pool.submit(score, root, p) for p in paths]
        for job in jobs:
            job.result()
    samples = []
    for path in paths:
        with np.load(root/'scored'/path.name) as z:
            samples.append(z['hits'])
    hits = np.stack(samples).reshape(len(paths), 2, 4, 2, 2, 2, len(METRICS))
    joint = hits.all(axis=(3, 5))
    rates = joint.mean(2)
    draws = np.random.default_rng(640).integers(len(paths), size=(5000,len(paths)))
    low, high = np.quantile(rates[draws].mean(1), [.025, .975], axis=0)
    summary = dict(**quality, metrics=METRICS, rate_by_count_seed_metric=rates.mean(0).tolist(),
        interval=[low.tolist(), high.tolist()], full_layouts_by_seed=joint[...,0].all(axis=(1,2)).sum(0).tolist(),
        rates_by_count_arm_seed_metric=hits.all(5).mean((0,2)).tolist(),
        qualified=bool(len(paths) >= 24 and (low[...,0] >= .75).all()))
    (root/'transfer.json').write_text(json.dumps(summary,indent=2)+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--score',action='store_true')
    args=p.parse_args()
    run(args.root,args.score)
