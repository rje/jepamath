"""Test recording detail on the double- and usual-movement whole-layout benchmark."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path

import numpy as np
import torch
from dense_motion.connector_coat_data import painted_owners
from dense_motion.native_marker_recovery import readers
from dense_motion.native_strong_separation import paired_rows
from dense_motion.repaint_motion_resolution import ARMS, measure
from dense_motion.repaint_scale_displacement import owners
from dense_motion.sideways_contact_transfer import coatings, render, settings
from dense_motion.three_cap_assembly import Reject


def scene(root, panel, c, k, *, grid=None):
    torch.set_num_threads(1)
    ident = panel * 1000000 + c * 200000 + k * 1000
    dest = root / str(panel) / f'{ident}.npz'
    if dest.exists() or dest.with_suffix('.rejected').exists():
        return
    home = root.parent
    teaching = panel in (509, 511)
    ref = paired_rows(home, panel, ident) if teaching or panel == 572 else None
    if teaching and ref is None:
        dest.with_suffix('.rejected').write_text('Original filmed benchmark unverified')
        return
    if panel == 572:
        assert ref is not None
    n = 3 + (k // 4 + c) % 2
    paint, coats = settings(101+c, k, n, not teaching), coatings(ident, c, k, not teaching)
    strong = readers(home)[1]
    flags = np.ones((2, 2, 2, 3), bool)
    totals = np.zeros((*flags.shape, 3))
    den = np.zeros(flags.shape[:-1], int)
    thresholds = np.ones((*flags.shape, len(grid)), bool) if grid is not None else None
    relations = None
    try:
        for a, q, t in np.ndindex(2, 2, 2):
            renderer = partial(render, sign=t, strength=(.48, .96)[a], early_rotation=True)
            film = renderer(ident, c, k, n, paint, coats[q], capture_high=True)
            truth = owners(film)
            if truth is None:
                truth = painted_owners(film, ident, c, k, paint, coats[q], renderer)
            if (truth < 0).any():
                raise Reject('Physical membership unverified')
            observed = truth[..., None] == truth[..., None, :]
            np.testing.assert_array_equal(observed[0], observed[1])
            if relations is None:
                relations = observed
            np.testing.assert_array_equal(relations, observed)
            if ref is not None:
                for d, w in np.ndindex(*truth.shape[:2]):
                    physical = ref[a][0, q, t, d, w]['tr']
                    np.testing.assert_array_equal(physical[:, None] == physical, observed[d, w])
            hits, stats, count, _, _ = measure(film, truth, home, strong if a else (0., 0.),
                                               grid=grid, grid_flags=thresholds[a, :, q] if grid is not None else None)
            flags[a, :, q] &= hits
            totals[a, :, q] += stats
            den[a, :, q] += count
    except Reject as ex:
        if ref is not None:
            raise
        dest.with_suffix('.rejected').write_text(str(ex))
        return
    if teaching or panel == 572:
        with np.load(home/'native-repaint-student'/f'{panel}-layouts.npz') as old:
            np.testing.assert_array_equal(flags[..., 0], old['flags'][c*(24 if teaching else 16)+k, :, :, :, 1, 0])
    fields = {'thresholds': thresholds} if grid is not None else {}
    np.savez_compressed(dest, flags=flags, rates=totals/den[..., None, None], **fields)


def study(root, panel):
    folder = root / str(panel)
    folder.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(10) as pool:
        jobs = [pool.submit(scene, root, panel, c, k) for c, k in np.ndindex(4, 16)]
        for job in jobs:
            job.result()
    flags, rates = [], []
    for c, k in np.ndindex(4, 16):
        f = folder/f'{panel*1000000+c*200000+k*1000}.npz'
        if not f.exists():
            assert f.with_suffix('.rejected').exists()
            flags.append(np.zeros((2, 2, 2, 3), bool))
            continue
        with np.load(f) as z:
            flags.append(z['flags'])
            rates.append(z['rates'])
    flags = np.stack(flags).astype(int)
    count = flags.sum(0)
    out = dict(verified=len(rates), arms=ARMS, complete=count.tolist(), rates=np.mean(rates, axis=0).tolist(), contrasts={})
    ok = len(rates) >= 61 and (count[..., 2] >= 48).all()
    ids = np.random.default_rng(panel).integers(64, size=(10000, 64))
    for a in (0, 1):
        diff = flags[..., 2] - flags[..., a]
        lo, hi = np.quantile(diff[ids].sum(1), [.025, .975], axis=0)
        gain = diff.sum(0)
        ok &= (lo[0, :, 1] > 0).all()
        if a == 0:
            ok &= (gain[0, :, 1] >= 6).all() and (gain[1] >= -2).all()
        out['contrasts'][ARMS[a]] = dict(gain=gain.tolist(), lower=lo.tolist(), upper=hi.tolist())
    out['qualifies'] = bool(ok)
    (root/f'{panel}.json').write_text(json.dumps(out, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('panel', type=int, choices=[572,590])
    args = parser.parse_args()
    if args.panel == 590:
        assert json.loads((args.root/'572.json').read_text())['qualifies']
        assert json.loads((args.root.parent/'repaint-motion-resolution/588.json').read_text())['passes']
    study(args.root, args.panel)
