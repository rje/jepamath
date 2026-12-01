"""Collect filmed possible and active edge labels on disjoint paired-geometry banks."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import gzip
import json
from pathlib import Path
import pickle

import numpy as np
import torch

from dense_motion.connector_coat_data import painted_owners
from dense_motion.group_consistency import correct
from dense_motion.native_marker_recovery import readers
from dense_motion.repaint_corridor_evidence import evidence
from dense_motion.repaint_factorial_teaching import ordinary_rows
from dense_motion.repaint_filmed_neighbors import end_prior, features, start_prior
from dense_motion.repaint_neighbor_score import models
from dense_motion.repaint_scale_displacement import owners
from dense_motion.sideways_contact_transfer import coatings, render, settings
from dense_motion.three_cap_assembly import Reject


@torch.inference_mode()
def stage(root, panel, camera, rank, held_paint=False):
    torch.set_num_threads(1)
    ident = panel * 1000000 + camera * 200000 + rank * 1000
    dest = root / str(panel) / f'{ident}.pkl.gz'
    reject = dest.with_suffix('.rejected')
    if (dest.exists() and dest.with_suffix('.summary.npz').exists()) or reject.exists():
        return
    paint = settings(101 + camera, rank, 4, held_paint)
    coats = coatings(ident, camera, rank, held_paint)
    home = root.parent
    frozen = home / 'repaint-filmed-neighbors'
    arm = json.loads((frozen / 'training.json').read_text())['selected']
    priors = models(frozen, (509, 511))
    movement, cuts = readers(home)
    reference = area = None
    flags = np.ones((2, 2, 2, 2, 2), bool)
    counts = np.zeros((2, 2, 3), int)
    rows = {}
    try:
        for g, a, q, t in np.ndindex(2, 2, 2, 2):
            renderer = partial(render, sign=t, strength=(.48, .96)[a], early_rotation=True,
                               chain_arrangement=('open', 'folded')[g], fold_clearance=True)
            film = renderer(ident, camera, rank, 4, paint, coats[q])
            movies, masks = film['movies'], film['track_masks']
            np.testing.assert_array_equal(movies[:, 0], np.broadcast_to(movies[0, 0], movies[:, 0].shape))
            if area is None:
                area = film['area']
            np.testing.assert_allclose(area, film['area'], rtol=1e-12)
            if (masks.sum((-1, -2)) < 12).any() or (masks.sum(2) > 1).any():
                raise Reject('Cap footprint missing or overlapping')
            truth = owners(film)
            if truth is None:
                truth = painted_owners(film, ident, camera, rank, paint, coats[q], renderer)
            if (truth < 0).any():
                raise Reject('Missing filmed ownership')
            rel = truth[..., None] == truth[..., None, :]
            np.testing.assert_array_equal(rel[0], rel[1])
            if reference is None:
                reference = rel
            np.testing.assert_array_equal(rel, reference)
            assert len({part.tobytes() for part in rel[0]}) == 8
            frequency = rel[0].mean(0)
            pairs = np.transpose(np.triu_indices(4, 1))
            np.testing.assert_array_equal(pairs[frequency[tuple(pairs.T)] >= .5], [[0, 1], [1, 2], [2, 3]])
            group = {(s,d,w):r for s,d,w,r in ordinary_rows(film, truth, home, include_centers=True)}
            for s in (0, 1):
                initial = start_prior([group[s, 0, w] for w in range(len(movies))])
                for d, w in np.ndindex(2, len(movies)):
                    r = group[s, d, w]
                    possible, known = initial if d == 0 else end_prior(r, frequency)
                    witnessed = np.isfinite(r['y'])
                    active = r['y'] == 0
                    px = features(r)
                    contrast = np.abs(movies[w, 4*d].astype(np.int16) - film['empty']).max(-1)
                    _, color = evidence(r['centers'], r['pair'], contrast)
                    full = np.column_stack((px, color[:, :2]/255)).astype(np.float32)
                    assert np.isfinite(full).all()
                    join = movement[s](torch.from_numpy(r['x'])).numpy() > (cuts[s] if a else 0.)
                    permitted = np.mean([net(torch.from_numpy(px)).numpy() for net in priors[s, arm]], axis=0) > 0
                    flags[g,a,s,q,0] &= correct(r, join & permitted)
                    flags[g,a,s,q,1] &= correct(r, np.where(witnessed, active, join))
                    eligible = possible & known
                    counts[s,0] += [len(known), (known & ~possible).sum(), eligible.sum()]
                    counts[s,1] += [eligible.sum(), (eligible & witnessed & ~active).sum(),
                                     (eligible & witnessed & active).sum()]
                    rec = {k:r[k] for k in ('x','n','pair','anchor','ov','area','tr')}
                    rec.update(prior_x=full, prior_y=np.where(known, possible, np.nan).astype('f'),
                               active_y=np.where(eligible & witnessed, active, np.nan).astype('f'),
                               frozen_join=join, frozen_prior=permitted)
                    rows[g,a,q,t,s,d,w] = rec
    except Reject as exc:
        reject.write_text(str(exc))
        return
    tmp = dest.with_suffix('.tmp')
    with gzip.open(tmp, 'wb', compresslevel=1) as f:
        pickle.dump(rows, f, protocol=5)
    tmp.replace(dest)
    np.savez_compressed(dest.with_suffix('.summary.npz'), flags=flags, counts=counts)


def collect(root, ranks, pilot):
    result = {}
    tasks = []
    for p in (612, 614):
        (root / str(p)).mkdir(parents=True, exist_ok=True)
        tasks.extend((root, p, c, k) for c, k in np.ndindex(4, ranks))
    with ProcessPoolExecutor(10) as pool:
        jobs = [pool.submit(stage, *task) for task in tasks]
        for job in jobs:
            job.result()
    for p in (612, 614):
        folder = root / str(p)
        rejected, flags, counts = {}, [], []
        for c,k in np.ndindex(4,ranks):
            ident = p * 1000000 + c * 200000 + k * 1000
            path = folder / f'{ident}.pkl.summary.npz'
            if path.exists():
                with np.load(path) as z:
                    flags.append(z['flags'])
                    counts.append(z['counts'])
            else:
                rejected[ident] = (folder / f'{ident}.pkl.rejected').read_text()
        if not counts:
            result[p] = dict(verified=0, rejected=rejected, qualifies=False)
            continue
        totals = np.sum(counts, axis=0)
        supported = (np.array(counts)[:,:, :,1:] > 0).sum(0)
        coverage = totals[:,:,1:].sum(-1) / totals[:,:,0].clip(1)
        folded = np.array(flags)[:,1,0,:,1,:]
        lost = ~folded[:,:,0]
        rescued = (lost & folded[:,:,1]).sum(0)
        ok = (len(flags) >= 54 and (coverage >= [.90,.95]).all() and (supported >= 35).all()
              and (totals[:,:,1:] >= 500).all() and (2*rescued >= lost.sum(0)).all())
        result[p] = dict(verified=len(flags), attempted=4*ranks, rejected=rejected, coverage=coverage.tolist(),
                         candidates_negative_positive=totals.tolist(), class_layouts=supported.tolist(),
                         folded_baseline_misses=lost.sum(0).tolist(), folded_rescued=rescued.tolist(),
                         complete=np.sum(flags,axis=0).tolist(), qualifies=bool(ok))
    (root / ('pilot.json' if pilot else 'quality.json')).write_text(json.dumps(result,indent=2) + '\n')
    return all(bank['verified'] > 0 for bank in result.values())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    if collect(args.root, 2, True):
        collect(args.root, 16, False)
