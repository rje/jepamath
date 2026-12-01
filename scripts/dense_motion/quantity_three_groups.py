"""Check whether three-by-three scenes and nearby card quantities are visually grounded."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import label, maximum_filter
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from dense_motion.quantity_density_exam import load_model
from dense_motion.quantity_equal_groups import materials
from dense_motion.quantity_flat_tiles import movie
from dense_motion.quantity_group_exam import partition
from dense_motion.quantity_group_lessons import tracks_from_maps


def peers(groups):
    return groups[:, None] == groups


def generate(args):
    root, cell, index, bank = args
    ident = bank * 1000000 + 10000 * cell + index
    rng = np.random.default_rng([bank, cell, index])
    result = materials(rng, 9, cell, group_counts=(3, 3))
    if result is None:
        return None
    clips, truth, pos, empty = result
    if np.array_equal(peers(truth[0]), peers(truth[1])):
        return None
    try:
        cards = np.array([movie(rng, n, cell, empty) for n in (8, 9, 10)])
    except ValueError:
        return None
    np.savez_compressed(root / f'{ident}.npz', clips=clips, truth=truth,
                        pos=pos, empty=empty, cards=cards)
    return ident


def exact_partition(home, heat, seed, pos, truth):
    paths = tracks_from_maps(heat, refine=True)
    if paths is None or len(paths) != len(truth):
        return False
    dist = cdist(paths[:, 0], pos)
    a, b = linear_sum_assignment(dist)
    pred = partition(home / 'quantity-group-lessons', paths, seed, 'observed')
    return dist[a, b].max() <= 3 and np.array_equal(peers(pred), peers(truth[b]))


@torch.inference_mode()
def read(args):
    root, ident, model_folder = args
    torch.set_num_threads(1)
    with np.load(root / f'{ident}.npz') as data:
        clips = np.concatenate((data['clips'], data['cards']))
        delta = np.abs(clips.astype('i2') - data['empty']).max(-1)
        x = torch.tensor(delta.clip(0, 48).astype('f') / 48).reshape(-1, 1, 128, 128)
        counts, hits = [], []
        for seed in (0, 1):
            net = load_model(model_folder, 'context', seed)
            heat = net(x).square()[:, 0].numpy()
            peaks = [label((f >= .4) & (maximum_filter(f, 5) == f), np.ones((3, 3)))[1] for f in heat]
            counts.append(np.median(np.reshape(peaks, (5, 5)), axis=1))
            scenes = heat.reshape(5, 5, 128, 128)[:2]
            hits.append([[exact_partition(root.parent, np.repeat(h[:1], 5, 0) if still else h,
                                          seed, data['pos'], truth)
                          for h, truth in zip(scenes, data['truth'])] for still in (False, True)])
    return counts, hits


def run(home, expanded=False, bank=816):
    if not json.loads((home / 'quantity-group-reliability/decision.json').read_text())['qualified']:
        return
    if bank == 820:
        decision = home/'quantity-high-stock/development/decision.json'
        if not expanded or not decision.exists() or not json.loads(decision.read_text())['qualified']:
            return
    root = home / ('quantity-three-groups' if bank==816 else 'quantity-three-groups-820')
    dest = home/'quantity-high-stock'/('development' if bank==816 else 'independent') if expanded else root
    model_folder = home/('quantity-high-stock' if expanded else 'quantity-context-density')
    dest.mkdir(parents=True, exist_ok=True)
    root.mkdir(exist_ok=True)
    with ProcessPoolExecutor(4) as pool:
        if expanded and bank==816:
            ids=json.loads((root/'decision.json').read_text())['layouts']
        else:
            draws = list(pool.map(generate, [(root, c, k, bank) for c in range(4) for k in range(12)]))
            ids = [i for c in range(4) for i in [v for v in draws[c*12:(c+1)*12] if v][:6]]
        if len(ids) != 24:
            (dest / 'decision.json').write_text(json.dumps(dict(qualified=False, layouts=ids, reason='physical admission')))
            return
        rows = list(pool.map(read, [(root, i, model_folder) for i in ids]))
    counts = np.array([r[0] for r in rows])
    grouping = np.array([r[1] for r in rows]).all(-1)
    palettes = np.array(ids) % 1000000 // 10000
    credit = []
    for i, values in enumerate(counts):
        decks = counts[palettes != palettes[i], :, 2:]
        distances = abs(decks[:, :, None, :] - values[None, :, :2, None])
        best = distances == distances.min(-1, keepdims=True)
        credit.append((best[..., 1] / best.sum(-1)).prod(-1).mean(0))
    retrieval = np.array(credit).reshape(4, 6, 2).mean(1)
    by_cell = grouping.reshape(4, 6, 2, 2).mean(1)
    cards = (counts[:, :, 2:] == [8, 9, 10]).mean(0)
    passed = (by_cell.mean(0)[:, 0].min() >= .75 and by_cell[[1, 3], :, 0].min() >= .75
              and retrieval.mean(0).min() >= .75 and retrieval[[1, 3]].min() >= .75
              and cards.min() >= .75 and np.min(by_cell.mean(0)[:, 0] - by_cell.mean(0)[:, 1]) >= .25)
    extra={}
    if expanded and bank==816:
        prior=json.loads((root/'decision.json').read_text())
        gain_g=by_cell.mean(0)[1,0]-np.mean(prior['grouping_by_palette'],axis=0)[1,0]
        gain_r=retrieval.mean(0)[1]-np.mean(prior['retrieval_by_palette'],axis=0)[1]
        retained=json.loads((home/'quantity-high-stock/retention/decision.json').read_text())
        baseline=json.loads((home/'quantity-group-reliability/decision.json').read_text())
        assert retained['layouts']==baseline['layouts']
        change=np.array(retained['joint'])[...,0]-np.array(baseline['joint'])[...,0]
        extra=dict(grouping_gain_seed1=float(gain_g),retrieval_gain_seed1=float(gain_r),retention_change=change.tolist())
        passed=passed and gain_g>=.10 and gain_r>=.10 and change.min()>=-.05
    result = dict(**extra, qualified=bool(passed), layouts=ids, grouping_by_palette=by_cell.tolist(),
                  retrieval_by_palette=retrieval.tolist(), card_accuracy=cards.tolist())
    np.savez_compressed(dest / 'layouts.npz', ids=ids, counts=counts, grouping=grouping, retrieval=credit)
    (dest / 'decision.json').write_text(json.dumps(result, indent=2) + '\n')
    print('three groups', passed, by_cell.mean(0), retrieval.mean(0), cards, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('home', type=Path)
    parser.add_argument('--expanded', action='store_true')
    parser.add_argument('--bank', type=int, choices=[816,820], default=816)
    args=parser.parse_args()
    run(args.home.resolve(),args.expanded,args.bank)
