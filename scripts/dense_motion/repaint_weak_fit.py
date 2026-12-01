"""Relearn weak joins on the frozen repaint student's proposed parts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from dense_motion.constant_area_fit import PairReader, train
from dense_motion.expected_motion_groups import ARMS
from dense_motion.native_forecast_groups import prepare, rows_for

LOCK = 'repaint-weak-grouping-lock.json'


def data_folder(root, panel):
    return root / str(panel)


def read_report(root, name):
    return json.loads((root / f'{name}.json').read_text())


def eligible(root):
    primary = read_report(root.parent / 'native-repaint-student', 572)
    return (primary['qualifies'] and not primary['weak_absolute']
            and read_report(root, 572)['weak_relearn_opportunity']
            and all(read_report(root, p)['qualifies_teaching'] for p in (509, 511)))


def evaluate(root, panel):
    import torch
    from dense_motion.group_consistency import correct
    from dense_motion.native_marker_recovery import readers

    old, _ = readers(root.parent)
    trained = {}
    for seed in range(2):
        for name, _, _ in ARMS:
            network = PairReader()
            path = root / 'results' / f'{seed}-{name}.pt'
            network.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
            trained[seed, name] = network.eval()

    n = 64 if panel == 576 else 96
    valid = np.zeros(n, bool)
    flags = np.zeros((n, 2, 2, 4), bool)
    for i in range(n):
        cell, rank = divmod(i, n // 4)
        ident = panel * 1000000 + cell * 200000 + rank * 1000
        path = data_folder(root, panel) / f'{ident}.pkl.gz'
        if not path.exists():
            assert path.with_suffix('.rejected').exists()
            continue
        rows = rows_for(path)
        assert rows is not None
        valid[i] = True
        flags[i] = True
        with torch.inference_mode():
            for (s, q, t, d, w), row in rows.items():
                x, late = map(torch.from_numpy, row['single_forecast'])
                for a, (name, _, _) in enumerate(ARMS):
                    decisions = trained[s, name](late if name == 'late' else x).numpy() > 0
                    flags[i, s, q, a] &= correct(row, decisions)
                flags[i, s, q, 3] &= correct(row, old[s](x).numpy() > 0)
    if panel != 576:
        with np.load(root / f'{panel}-layouts.npz') as saved:
            np.testing.assert_array_equal(flags[..., 3], saved['flags'][..., 0])
    total = flags.sum(0)
    delta = flags[:, :, 1, 0, None].astype(int) - flags[:, :, 1, 1:]
    idx = np.random.default_rng(panel).integers(n, size=(10000, n))
    lower, upper = np.quantile(delta[idx].sum(1), [.025, .975], axis=0)
    report = dict(verified=int(valid.sum()), order=['forecast','late','shifted','original'],
                  complete=total.tolist(), prominent_gains=delta.sum(0).tolist(),
                  lower=lower.tolist(), upper=upper.tolist())
    if panel == 576:
        report['qualifies'] = bool(valid.sum() >= 61 and (total[..., 0] >= 48).all()
                                   and (delta.sum(0) >= 6).all() and (lower > 0).all())
    (root / f'group-{panel}.json').write_text(json.dumps(report, indent=2)+'\n')
    np.savez_compressed(root / f'group-{panel}-layouts.npz', valid=valid, complete=flags)
    return total


def screen(root):
    scores = np.stack([evaluate(root, panel) for panel in (509, 511)])
    deltas = scores[:, :, 1, 0, None] - scores[:, :, 1, 1:]
    gate = bool((scores[:, :, 1, 0] >= 48).all() and (deltas >= 0).all()
                and (deltas.mean(0) >= 6).all()
                and (scores[:, :, 0, 0] >= scores[:, :, 0, 3] - 2).all())
    (root / 'training.json').write_text(json.dumps(dict(qualifies=gate,
        gains=deltas.tolist(), complete=scores.tolist()), indent=2)+'\n')


def fresh(root):
    from dense_motion.native_strong_separation import gather
    from dense_motion.repaint_weak_regions import render_bank

    assert eligible(root) and read_report(root, 'training')['qualifies']
    with ProcessPoolExecutor(8) as pool:
        jobs = [pool.submit(gather, root.parent, 576, cell, fold, False)
                for cell in range(4) for fold in range(2)]
        for job in jobs:
            job.result()
    render_bank(root, 576)
    evaluate(root, 576)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('prepare', 'train', 'screen', 'fresh'))
    parser.add_argument('root', type=Path)
    parser.add_argument('out', nargs='?', type=Path)
    args = parser.parse_args()
    if args.mode == 'prepare':
        assert eligible(args.root)
        prepare(args.root, source=data_folder, lock_name=LOCK)
    elif args.mode == 'train':
        train(args.root, args.out, lock=LOCK, arms=ARMS, steps=8000,
              training_file='{seed}-training.npz')
    elif args.mode == 'screen':
        screen(args.root)
    else:
        fresh(args.root)
