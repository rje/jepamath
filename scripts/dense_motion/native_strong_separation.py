"""Test frozen ordinary-video grouping when physical separation is doubled."""
import argparse
import fcntl
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path

import numpy as np
import torch

from dense_motion.constant_area_fit import PairReader
from dense_motion.expected_motion_groups import ARMS
from dense_motion.group_consistency import correct
from dense_motion.initial_scale_confirmation import choose, multiscale
from dense_motion.localized_probes import read
from dense_motion.passive_contact_data import collect
from dense_motion.passive_proposal_ceiling import outcome
from dense_motion.sideways_contact_transfer import render


def render_strong(*args, **kwargs):
    strong = render(*args, **kwargs, early_rotation=True, strength=.96)
    if len(args) == 6 and not kwargs.get('edit', False):
        weak = render(*args, **kwargs, early_rotation=True)
        np.testing.assert_array_equal(weak['movies'][:, :3], strong['movies'][:, :3])
        np.testing.assert_array_equal(weak['movies'][0], strong['movies'][0])
    return strong


def gather(home, panel, cell, fold, strong):
    name = 'native-strong-rotation' if strong else 'native-early-rotation'
    folder = home / f'{name}-{panel}'
    folder.mkdir(exist_ok=True)
    limits = json.loads((home/'observed-size-marker/locked.json').read_text())['threshold']
    collect(folder, panel, cell, fold,
            renderer=render_strong if strong else partial(render, early_rotation=True),
            include_direction=True, marker_readout=multiscale,
            select_marker=partial(choose, limits=limits), training_layouts=panel in (509, 511),
            single_forecast=True)


def paired_rows(home, panel, ident):
    samples = []
    for tag in ('early', 'strong'):
        path = home / f'native-{tag}-rotation-{panel}' / f'{ident}.pkl.gz'
        if not path.exists():
            assert path.with_name(f'{ident}.rejected').exists()
            return None
        samples.append(read(path))
    weak, strong = samples
    assert weak['starts'] == strong['starts'] and weak['scale_choices'] == strong['scale_choices']
    assert weak['rows'].keys() == strong['rows'].keys()
    for key, row in weak['rows'].items():
        s, q, t, d, w = key
        other = strong['rows'][key]
        if not d:
            np.testing.assert_array_equal(row['pair'], other['pair'])
        refs = [sample['rows'][s, coat, t, d, w]['tr'] for sample in samples for coat in (0, 1)]
        if any((v < 0).any() or not np.array_equal(refs[0], v) for v in refs):
            return None
    return [sample['rows'] for sample in samples]


@torch.inference_mode()
def assess(root, panel):
    home = root.parent
    n = 64 if panel == 558 else 96
    models = {}
    for s in (0, 1):
        for name, _, _ in ARMS:
            net = PairReader()
            net.load_state_dict(torch.load(home/'native-forecast-groups/results'/f'{s}-{name}.pt',
                                           weights_only=True, map_location='cpu'))
            models[s, name] = net.eval()
    exact = np.zeros((n, 2, 2, 2, len(ARMS)), bool)
    feasible = np.zeros(exact.shape[:4], bool)
    failures = {}
    tracking = np.zeros((2, 2, 2, 2), int)
    matched = np.zeros(n, bool)
    for i in range(n):
        cell, rank = divmod(i, n//4)
        pair = paired_rows(home, panel, panel*1000000 + cell*200000 + rank*1000)
        if pair is None:
            continue
        matched[i] = True
        exact[i] = True
        feasible[i] = True
        for amplitude, rows in enumerate(pair):
            for (s, q, t, d, w), row in rows.items():
                reason = outcome(row)
                feasible[i, amplitude, s, q] &= reason == 'possible'
                failures.setdefault(f'{amplitude}_{s}_{q}', Counter())[reason] += 1
                x, late = row['single_forecast']
                tracking[amplitude, s, q] += [(x[:, -1] == 0).sum(), len(x)]
                for a, (name, _, _) in enumerate(ARMS):
                    logits = models[s, name](torch.from_numpy(late if name == 'late' else x))
                    exact[i, amplitude, s, q, a] &= correct(row, logits.numpy() > 0)
    if panel in (509, 511):
        with np.load(home/'native-forecast-groups'/f'{panel}-layouts.npz') as saved:
            np.testing.assert_array_equal(exact[matched, 0], saved['complete'][matched])
    indices = np.random.default_rng(panel).integers(n, size=(10000, n))
    gains = exact[:, 1].astype(int) - exact[:, 0]
    lower, upper = np.quantile(gains[indices].sum(1), [.025, .975], axis=0)
    assert not (exact & ~feasible[..., None]).any()
    total = exact.sum(0)
    gate = (matched.sum() >= (61 if panel == 558 else 90)
            and (total[1, :, 1, 0] >= 48).all()
            and (gains.sum(0)[:, 1, 0] >= 6).all() and (lower[:, 1, 0] > 0).all())
    out = dict(panel=panel, layouts=n, verified=int(matched.sum()), qualifies=bool(gate),
               score_axes=['amplitude', 'visual seed', 'paint', 'reader'],
               reader_order=[name for name, _, _ in ARMS], complete=total.tolist(),
               gains=gains.sum(0).tolist(), lower=lower.tolist(), upper=upper.tolist(),
               attainable=feasible.sum(0).tolist(), proposal_reasons=failures,
               tracking_counts_missing_total=tracking.tolist())
    np.savez_compressed(root/f'{panel}-layouts.npz', matched=matched, complete=exact, attainable=feasible)
    (root/f'{panel}.json').write_text(json.dumps(out, indent=2)+'\n')
    return gate


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=('gather', 'assess'))
    p.add_argument('root', type=Path)
    p.add_argument('panel', type=int, choices=(509, 511, 558))
    args = p.parse_args()
    if args.panel == 558:
        assert all(json.loads((args.root/f'{n}.json').read_text())['qualifies'] for n in (509, 511))
    if args.mode == 'gather':
        # Two supervisors can request the same panel while neighboring panels render.
        workers = 16 if args.panel == 558 else 8
        with (args.root/f'gather-{args.panel}.lock').open('a') as lock, ProcessPoolExecutor(workers) as pool:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            jobs = [pool.submit(gather, args.root.parent, args.panel, c, f, strong)
                    for strong in ((False, True) if args.panel == 558 else (True,))
                    for c, f in np.ndindex(4, 2)]
            for job in jobs:
                job.result()
    else:
        assess(args.root, args.panel)
