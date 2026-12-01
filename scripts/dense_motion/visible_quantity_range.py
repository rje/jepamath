"""Test the frozen shared ownership reader on separate moving objects across quantities."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch

from resize_lesson.render import build, Reject
from dense_motion.original_count_transfer import assess
from dense_motion.repaint_folded_predict import predict_tracked
from dense_motion.shared_ownership_predict import predict

QUANTITIES = (2, 3, 4, 5)
STOCKS = np.repeat(QUANTITIES, 2)
ARMS = ('shared', 'original')


def stage(root, cell, rank):
    ident = 672000000 + 10000 * cell + rank
    path = root / 'films' / f'{ident}.npz'
    rejected = path.with_suffix('.rejected')
    if path.exists() or rejected.exists():
        return
    try:
        data, meta, movies = build(ident, cell, True, stock_counts=STOCKS)
    except Reject as exc:
        rejected.write_text(str(exc))
        return
    frames = np.asarray(movies)[:, :, ::4]
    assert frames.shape == (8, 2, 5, 128, 128, 3) and meta['core'] >= 8
    keep = data['box'].repeat(8, 0).repeat(8, 1) & ~data['hopper']
    tmp = path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp, clips=frames, keep=keep, empty=data['empty'],
                        areas=meta['areas'], retries=json.dumps(meta['rejections']))
    tmp.replace(path)


def score(root, path):
    dest = root / 'scored' / path.name
    if dest.exists():
        return
    torch.set_num_threads(1)
    counts = np.empty((8, 2, 2, 2, 2), dtype=np.int16)
    hits = np.empty((*counts.shape, 4), dtype=bool)
    with np.load(path) as z:
        movies, empty, keep = (z[k] for k in ('clips', 'empty', 'keep'))
    for k, movie, seed in np.ndindex(8, 2, 2):
        clip = movies[k, movie]
        methods = (predict(root.parent/'shared-ownership', clip, empty, keep, seed),
                   predict_tracked(root.parent, clip, empty, keep, seed, (612, 614), 'movie'))
        for arm, answers in enumerate(methods):
            for d, ans in enumerate(answers):
                i = k, movie, seed, arm, d
                counts[i] = ans['count']
                hits[i] = assess(clip[d*4], empty, keep, ans, STOCKS[k])
    tmp = dest.with_suffix('.tmp.npz')
    np.savez_compressed(tmp, counts=counts, hits=hits)
    tmp.replace(dest)


def summarize(root, paths, cells):
    hit, counts, areas = [], [], []
    for path in paths:
        with np.load(root/'scored'/path.name) as z:
            hit.append(z['hits'])
            counts.append(z['counts'])
        with np.load(path) as z:
            areas.append(z['areas'][:, 1, [0, -1]])
    exact, coverage, fg = (np.stack(hit)[..., i].all((2, -1)) for i in (0, 2, 3))
    joint = exact.reshape(len(paths), 4, 2, 2, 2)
    rng = np.random.default_rng(672)
    draw = np.concatenate([rng.choice(np.flatnonzero(cells == c), (5000, int((cells == c).sum()))) for c in range(4)], axis=1)
    lo, hi = np.quantile(joint.mean(2)[draw].mean(1), [.025, .975], axis=0)
    err = np.stack(counts) - STOCKS[None, :, None, None, None, None]
    ar = np.stack(areas)
    changed = abs(ar[..., 1] / ar[..., 0] - 1) >= .15
    end = ar[..., 1].reshape(-1, 4, 2)
    reverse = end[:, :-1, :, None] > end[:, 1:, None, :]
    report = dict(quantities=QUANTITIES, axes='quantity, detector seed, reader', readers=ARMS,
                  stocks_per_count=2*len(paths), complete=joint.sum((0, 2)).tolist(),
                  lower=lo.tolist(), upper=hi.tolist(), complete_foreground=bool(fg.all()),
                  complete_coverage=coverage.reshape(joint.shape).sum((0,2)).tolist(),
                  changed_stocks=changed.reshape(-1,4,2).sum((0,2)).tolist(),
                  changed_complete=(exact & changed[...,None,None]).reshape(joint.shape).sum((0,2)).tolist(),
                  visible_area_order_reversed=reverse.sum((0,2,3)).tolist(), area_comparisons_per_adjacent_pair=len(paths)*4,
                  over_endpoints=(err>0).reshape(-1,4,2,2,2,2,2).sum((0,2,3,6)).tolist(),
                  under_endpoints=(err<0).reshape(-1,4,2,2,2,2,2).sum((0,2,3,6)).tolist(),
                  qualified=bool((joint.mean((0,2))[...,0]>=.80).all() and (lo[...,0]>=.75).all()))
    (root/'result.json').write_text(json.dumps(report,indent=2)+'\n')


def run(root):
    (root/'films').mkdir(parents=True,exist_ok=True)
    (root/'scored').mkdir(exist_ok=True)
    with ProcessPoolExecutor(8) as pool:
        jobs = [pool.submit(stage,root,c,k) for c,k in np.ndindex(4,8)]
        for job in jobs:
            job.result()
    paths = sorted((root/'films').glob('[0-9]*.npz'))
    rejected = {p.stem:p.read_text() for p in (root/'films').glob('*.rejected')}
    assert len(paths) + len(rejected) == 32
    cells = np.array([(int(p.stem)-672000000)//10000 for p in paths],dtype=int)
    by_cell = np.bincount(cells,minlength=4)
    enough = len(paths)>=24 and by_cell.min()>=4
    (root/'admission.json').write_text(json.dumps(dict(attempted=32,admitted=len(paths),by_cell=by_cell.tolist(),
                                                       rejected=rejected,adequate=bool(enough)),indent=2)+'\n')
    if enough:
        with ProcessPoolExecutor(8) as pool:
            list(pool.map(score,[root]*len(paths),paths))
        summarize(root,paths,cells)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    run(parser.parse_args().root.resolve())
