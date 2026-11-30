"""Score ordinary first-frame pair decisions and complete physical group queries on held layouts."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from dense_motion.appearance_lesson_score import model, scores
from dense_motion.connector_coat_data import label_graph


def system(root, s, arm):
    parent = root.parent/'connector-coat-485'
    path = parent/'results'/f'{s}-{arm}-8000.pt' if arm != 'start' else root.parent/'painted-appearance/results'/f'{s}-varied-8000.pt'
    net = model().eval()
    net.load_state_dict(torch.load(path, weights_only=True, map_location='cpu'))
    return net


def bounds(v, boot):
    return [float(v.mean()), *map(float, np.quantile(v[boot].mean(1), [.025, .975]))]


def evaluate(root, s, trained):
    arms = ('start', 'tray', 'varied') if trained else ('start',)
    nets = {a: system(root, s, a) for a in arms}
    ids = []
    pair, layout = {}, {}
    missing, strata = [], []
    for c in range(4):
        f = np.load(root/f'{c}.npz')
        world = f['world']
        p = f['pairs']
        p = p[p[:, 1] == s]
        matched = np.load(root/f'paired-{c}-{s}.npz')['pictures']
        for ident in f['ids']:
            ids.append(int(ident))
            take = p[:, 0] == ident
            y = p[take, 6]
            missing.append(not len(y))
            for q in (0, 1):
                labels = {a: scores(net, matched[take, q], 'full') >= .5 if len(y) else [] for a, net in nets.items()}
                labels['path'] = p[take, 11+q]
                for a, predicted in labels.items():
                    pair.setdefault((a, q), []).append(float((predicted == y).mean()) if len(y) else 0.)
            with np.load(root/f'scene-{ident}.npz') as z:
                for q in (0, 1):
                    obs = world[(world[:, 0] == ident) & (world[:, 1] == s) & (world[:, 2] == q)]
                    data = []
                    for row in obs:
                        _, _, _, d, w = row[:5].astype(int)
                        prefix = f'{s}_{q}_{d}_{w}_'
                        data.append({k: z[prefix+k] for k in ('pair', 'x', 'y', 'anchor', 'ov', 'area', 'truth')})
                    raw = np.concatenate([r['x'] for r in data])
                    pred = {a: scores(net, raw, 'full') < .5 if len(raw) else [] for a, net in nets.items()}
                    pred['departure'] = np.concatenate([r['y'] == 0 for r in data])
                    for a, joins in pred.items():
                        ok = []
                        offset = 0
                        for row, r in zip(obs, data, strict=True):
                            end = offset+len(r['x'])
                            ok.append(bool(row[7]) and label_graph(len(r['ov']), r['pair'], joins[offset:end], r['anchor'], r['ov'], r['area'], r['truth']))
                            offset = end
                        assert offset == len(joins)
                        layout.setdefault((a, q), []).append(float(all(ok)))
                        if a in ('start', 'departure'):
                            assert all(ok) == bool((obs[:, 7].astype(bool) & obs[:, 9 if a == 'start' else 8].astype(bool)).all())
                    strata.append([int(ident), q, len(obs), len(raw)])
    assert len(set(ids)) == len(ids) == 64
    boot = np.random.default_rng(486992).integers(64, size=(10000, 64))
    result = dict(seed=s, layouts=64, no_matched_pair=int(sum(missing)), systems={}, effects={}, passed={})
    raw_stats = dict(ids=np.array(ids), observations=strata)
    for metric, source in [('pair', pair), ('complete', layout)]:
        val = {k: np.array(v) for k, v in source.items()}
        for (arm, q), v in val.items():
            key = f'{metric}_{arm}_{q}'
            result['systems'][key] = bounds(v, boot)
            raw_stats[key] = v
        if trained:
            effects = [bounds(val['varied', q]-val['tray', q], boot) for q in (0, 1)]
            result['effects'][metric] = effects
            result['passed'][metric] = bool(val['varied', 1].mean() >= (.85 if metric == 'pair' else .75)
                                            and effects[1][0] >= .1 and effects[1][1] > 0 and effects[0][0] >= -.05)
    tag = 'final' if trained else 'baseline'
    (root/f'{tag}-{s}.json').write_text(json.dumps(result, indent=2)+'\n')
    np.savez_compressed(root/f'{tag}-{s}-layouts.npz', **raw_stats)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    p.add_argument('seed', type=int)
    p.add_argument('--trained', action='store_true')
    args = p.parse_args()
    evaluate(args.root, args.seed, args.trained)
