"""Cross-bank transfer of a single motion cutoff for recorded and enlarged footage."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
from dense_motion.native_marker_recovery import readers
from dense_motion.repaint_motion_resolution import ARMS
from dense_motion.repaint_resolution_benchmark import scene
from dense_motion.repaint_shared_cutoff import GRID, TARGET, choose, position


def collect(root, panel):
    ranks = 24 if panel in (509, 511) else 16
    (root/str(panel)).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(10) as pool:
        jobs = [pool.submit(scene, root, panel, c, k, grid=GRID) for c, k in np.ndindex(4, ranks)]
        for j in jobs:
            j.result()
    return load(root, panel, ranks)


def load(root, panel, ranks):
    flags = np.zeros((4*ranks, 2, 2, 2, 3, len(GRID)), bool)
    valid = np.zeros(4*ranks, bool)
    for i in range(4*ranks):
        c, k = divmod(i, ranks)
        dest = root/str(panel)/f'{panel*1000000+c*200000+k*1000}.npz'
        if not dest.exists():
            assert dest.with_suffix('.rejected').exists()
            continue
        with np.load(dest) as z:
            flags[i] = z['thresholds']
        valid[i] = True
    if ranks == 24:
        with np.load(root.parent/'repaint-shared-threshold'/f'original-{panel}.npz') as old:
            np.testing.assert_array_equal(flags[..., 0, :], old['flags'])
            np.testing.assert_array_equal(valid, old['valid'])
    return flags, valid


def choose_all(flags):
    return np.array([[choose(flags[:, :, s, :, a].sum(0)) for a in range(3)] for s in range(2)])


def select(flags, choices):
    out = np.zeros(flags.shape[:-1], bool)
    for s, a in np.ndindex(2, 3):
        out[:, :, s, :, a] = flags[:, :, s, :, a, choices[s, a]]
    return out


def informed(root, flags):
    cuts = readers(root.parent)[1]
    result = np.zeros(flags.shape[:-1], bool)
    for s in (0, 1):
        for a, cut in enumerate((0., cuts[s])):
            result[:, a, s] = flags[:, a, s, :, :, position(cut)]
    return result


def screen(root):
    banks, valid = zip(*(collect(root, p) for p in (509, 511)))
    result = dict(arms=ARMS, grid=GRID.tolist(), panels={}, pooled=GRID[choose_all(np.concatenate(banks))].tolist())
    gains, controls = [], []
    ok = True
    for b, p in enumerate((509, 511)):
        choices = choose_all(banks[1-b])
        total = select(banks[b], choices).sum(0)
        base = informed(root, banks[b]).sum(0)
        delta = total[..., 2] - base[..., 0]
        gains.append(delta[0, :, 1])
        controls.append(total[0, :, 1, 2] - total[0, :, 1, 1])
        ok &= bool(valid[b].sum() >= 90 and (total[..., 2] >= TARGET[:, None, :]).all()
                   and (delta[1] >= -2).all() and (delta[0, :, 0] >= -2).all() and (delta[0, :, 1] >= 0).all())
        result['panels'][p] = dict(verified=int(valid[b].sum()), cuts=GRID[choices].tolist(),
                                   complete=total.tolist(), informed=base.tolist(), gain=delta.tolist())
    result['qualifies'] = bool(ok and (np.mean(gains, axis=0) >= 6).all() and (np.mean(controls, axis=0) > 0).all())
    (root/'training.json').write_text(json.dumps(result, indent=2)+'\n')


def confirm(root):
    training = json.loads((root/'training.json').read_text())
    assert training['qualifies'] and json.loads((root.parent/'repaint-motion-resolution/588.json').read_text())['passes']
    flags, valid = collect(root, 592)
    selected = select(flags, np.array([[position(v) for v in row] for row in training['pooled']]))
    base = informed(root, flags)
    total = selected.sum(0)
    ok = valid.sum() >= 61 and (total[..., 2] >= 48).all()
    ids = np.random.default_rng(592).integers(64, size=(10000, 64))
    report = dict(verified=int(valid.sum()), cuts=training['pooled'], arms=ARMS,
                  complete=total.tolist(), informed=base.sum(0).tolist(), contrasts={})
    for name, other in [('original_informed',base[..., 0]), ('enlarged_single',selected[..., 1])]:
        diff = selected[..., 2].astype(int) - other
        lo, hi = np.quantile(diff[ids].sum(1), [.025, .975], axis=0)
        gain = diff.sum(0)
        ok &= (lo[0, :, 1] > 0).all()
        if name == 'original_informed':
            ok &= (gain[0, :, 1] >= 6).all() and (gain[1] >= -2).all() and (gain[0, :, 0] >= -2).all()
        report['contrasts'][name] = dict(gain=gain.tolist(), lower=lo.tolist(), upper=hi.tolist())
    report['qualifies'] = bool(ok)
    (root/'592.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('--confirm', action='store_true')
    args = parser.parse_args()
    (confirm if args.confirm else screen)(args.root)
