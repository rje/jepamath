"""Measure dynamic features at higher spatial resolution within fixed native regions."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path

import numpy as np
import torch
from jepatrain.data import downsample
from dense_motion.connector_coat_data import painted_owners
from dense_motion.group_consistency import correct
from dense_motion.initial_scale_confirmation import choose, multiscale
from dense_motion.motion_evidence_held import changed_masks, locations, window
from dense_motion.native_forecast_groups import pair_features
from dense_motion.native_marker_recovery import geometry, readers
from dense_motion.native_motion_forecast import setup
from dense_motion.repaint_scale_displacement import SIZES, owners, run_one
from dense_motion.repaint_student_score import students
from dense_motion.sideways_contact_transfer import coatings, render, settings
from dense_motion.two_weak_probes import components

ARMS = ('native', 'enlarged', 'genuine')
OFFSETS = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])


def foreground(film):
    native = film['movies'].reshape(-1, 128, 128, 3)
    high = film['movies_high'].reshape(-1, 256, 256, 3)
    np.testing.assert_array_equal(downsample(high, 128), native)
    np.testing.assert_array_equal(downsample(film['empty_high'][None], 128)[0], film['empty'])
    result = []
    for frames, empty in ((downsample(native, 256), downsample(film['empty'][None], 256)[0]),
                          (high, film['empty_high'])):
        changed = (np.abs(frames.astype(np.int16) - empty).max(-1) > 10)
        result.append(changed.reshape(-1, 5, 256, 256))
    return result


def centers(masks, enlarged, genuine):
    estimates = [[], [], []]
    fallback = 0
    for mask in masks:
        pixels = np.argwhere(mask)
        base = pixels.mean(0)
        estimates[0].append(base)
        sub = (2 * pixels[:, None] + OFFSETS).reshape(-1, 2)
        supports = [sub[v[tuple(sub.T)]] for v in (enlarged, genuine)]
        if all(len(v) for v in supports):
            for arm, support in enumerate(supports, start=1):
                estimates[arm].append((support.mean(0) + .5) / 2 - .5)
        else:
            fallback += 1
            for arm in (1, 2):
                estimates[arm].append(base)
    return [np.array(p).reshape(-1, 2) for p in estimates], fallback


@torch.inference_mode()
def measure(film, truth, home, cutoffs, *, grid=None, grid_flags=None, records=None):
    detectors, limits = setup(home)
    fitted, (heads, _) = students(home/'native-repaint-student'), readers(home)
    flags = np.ones((2, 3), bool)
    totals = np.zeros((2, 3, 3))
    den = np.zeros(2, int)
    fallback = regions = 0
    enlarged, genuine = foreground(film)
    frames = torch.from_numpy(film['movies'].reshape(-1, 128, 128, 3))
    keep = window(film)
    for s, (selector, cut, _) in enumerate(detectors):
        use, _ = choose(selector, cut, frames[0], film['empty'], keep, s, limits)
        net = fitted[s][0]
        heat = multiscale(net, frames) if use else net(frames)[:, 0].sigmoid().numpy()
        for w, clip in enumerate(film['movies']):
            masks = [changed_masks(im, film['empty'], keep, locations(h, keep, 'centroid', cut))
                     for im, h in zip(clip, heat[5*w:5*w+5], strict=True)]
            positions = []
            for f, group in enumerate(masks):
                points, lost = centers(group, enlarged[w, f], genuine[w, f])
                fallback += lost
                regions += len(group)
                positions.append(points)
            native, up, high = zip(*positions, strict=True)
            for d in (0, 1):
                f = 4 * d
                row = geometry(masks[f], native[f], film['track_masks'][w, f], truth[d, w])
                pair = row['pair']
                base = pair_features(native, d, pair)[0]
                two = len(set(row['tr'])) == 2
                den[s] += two
                if records is not None:
                    from dense_motion.repaint_weak_regions import film_labels
                    removals = film['end_departures' if d else 'departures'][w]
                    row['y'] = film_labels(clip[f], removals, masks[f], pair)
                    row['features'] = []
                    records[s, d, w] = row
                for arm, observed in enumerate((native, up, high)):
                    x = base.copy()
                    if arm:
                        x[:, 1:9] = pair_features(observed, d, pair, match_positions=native)[0][:, 1:9]
                    if records is not None:
                        row['features'].append(x)
                    logits = heads[s](torch.from_numpy(x)).numpy()
                    if grid is not None:
                        remaining = np.flatnonzero(grid_flags[s, arm])
                        if len(remaining):
                            decisions = logits > grid[remaining, None]
                            patterns, index = np.unique(decisions, axis=0, return_inverse=True)
                            grid_flags[s, arm, remaining] = np.array([correct(row, pat) for pat in patterns])[index]
                    edge = logits > cutoffs[s]
                    hit = correct(row, edge)
                    flags[s, arm] &= hit
                    if two:
                        count = components(row['n'], pair[edge])[0]
                        totals[s, arm] += [count == 2, hit, count-2]
    return flags, totals, den, fallback, regions


@torch.inference_mode()
def scene(root, panel, c, k):
    torch.set_num_threads(1)
    ident = panel * 1000000 + c * 200000 + k * 1000
    home = root.parent
    dest = root / str(panel) / f'{ident}.npz'
    ref = home / 'repaint-scale-displacement' / str(panel) / dest.name
    if dest.exists():
        return
    if panel == 588:
        run_one(home / 'repaint-scale-displacement', panel, c, k)
        if not ref.is_file():
            assert ref.with_suffix('.rejected').is_file()
            return
    held = panel != 509
    n = 3 + (k // 4 + c) % 2
    paint, coats = settings(101+c, k, n, held), coatings(ident, c, k, held)
    flags = np.ones((2, 2, 2, 2, 3), bool)
    totals = np.zeros((*flags.shape, 3))
    den = np.zeros(flags.shape[:-1], int)
    fallback = regions = 0
    for i, j, q, t in np.ndindex(2, 2, 2, 2):
        strength = .48 if i == j else .48*SIZES[j]/SIZES[i]
        renderer = partial(render, sign=t, strength=strength, early_rotation=True, geometry_scale=SIZES[i])
        film = renderer(ident, c, k, n, paint, coats[q], capture_high=True)
        truth = owners(film)
        if truth is None:
            truth = painted_owners(film, ident, c, k, paint, coats[q], renderer)
        assert (truth >= 0).all()
        hits, stats, count, lost, seen = measure(film, truth, home, (0., 0.))
        flags[i, j, :, q] &= hits
        totals[i, j, :, q] += stats
        den[i, j, :, q] += count
        fallback += lost
        regions += seen
    rates = totals / den[..., None, None]
    with np.load(ref) as archived:
        np.testing.assert_array_equal(flags[..., 0], archived['flags'][..., 0])
        np.testing.assert_array_equal(rates[..., 0, :], archived['rates'][..., :3])
    np.savez_compressed(dest, flags=flags, rates=rates, fallback=fallback, regions=regions)


def study(root, panel):
    folder = root / str(panel)
    folder.mkdir(exist_ok=True)
    ranks = 2 if panel == 509 else 16
    with ProcessPoolExecutor(12) as pool:
        jobs = [pool.submit(scene, root, panel, c, k) for c, k in np.ndindex(4, ranks)]
        for job in jobs:
            job.result()
    flags, rates, fallback, regions = [], [], 0, 0
    for path in sorted(folder.glob('*.npz')):
        with np.load(path) as z:
            flags.append(z['flags'])
            rates.append(z['rates'])
            fallback += int(z['fallback'])
            regions += int(z['regions'])
    rejected = {}
    if panel == 588:
        bank = root.parent / 'repaint-scale-displacement' / str(panel)
        rejected = {p.stem: p.read_text() for p in bank.glob('*.rejected')}
    assert len(rates) + len(rejected) == 4*ranks
    rates = np.stack(rates)
    result = dict(verified=len(rates), arms=ARMS, metrics=['two_count', 'two_membership', 'two_signed_error'],
                  rates=rates.mean(0).tolist(), complete=np.sum(flags, 0).tolist(), fallback=fallback,
                  measured_regions=regions, contrasts={})
    idx = np.random.default_rng(panel).integers(len(rates), size=(10000, len(rates)))
    result['rejected'] = rejected
    qualifies = len(rates) >= (7 if panel == 509 else 61)
    for arm in range(2):
        effect = (rates[..., 2, 1] - rates[..., arm, 1]).mean(1)
        lo, hi = np.quantile(effect[idx].mean(1), [.025, .975], axis=0)
        mean = effect.mean(0)
        qualifies &= bool((mean[0, :, 1] >= .05).all() and (lo[0, :, 1] > 0).all()
                          and (mean[1, :, 1] >= -.02).all())
        result['contrasts'][ARMS[arm]] = dict(change=mean.tolist(), lower=lo.tolist(), upper=hi.tolist())
    result['passes'] = qualifies
    (root / f'{panel}.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('--confirm', action='store_true')
    args = parser.parse_args()
    if args.confirm:
        screen = json.loads((args.root / '586.json').read_text())
        if screen['passes']:
            study(args.root, 588)
    else:
        study(args.root, 509)
        study(args.root, 586)
