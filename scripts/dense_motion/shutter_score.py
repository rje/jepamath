"""Read continuous shutter movies using only frame measurements relative to the closed view."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from dense_motion.four_covers import make_histories
from dense_motion.glimpse_update import schedule
from dense_motion.revisit_fit import features, predict
from dense_motion.three_covers import histories
from learned_contributions.evaluate import draws
from motion_grouping.analyze import describe


def playback(sequence, partial_sites, mode, rng):
    """Produce frame-cache indices for movies. Timing is shared by the two worlds of a pair."""
    pairs = len(sequence) // 2
    pieces = [np.zeros((len(sequence), 1), dtype=int)]
    events = [((1, 2, 3, 4, 3, 2, 1, 0), group) for group in sequence.T]
    if mode != 'full':
        site_matches = sequence // 2 == partial_sites[:, None]
        assert site_matches.any(1).all()
        at = site_matches.argmax(1) if mode == 'prefix' else 4 - site_matches[:, ::-1].argmax(1)
        group = sequence[np.arange(len(sequence)), at]
        events.insert(0 if mode == 'prefix' else len(events), ((1, 2, 1, 0), group))
    # Padding each excursion with its final closed picture permits uniform batches.
    for stages, group in events:
        repeats = rng.integers(1, 4, size=(pairs, len(stages))).repeat(2, axis=0)
        boundaries = repeats.cumsum(1)
        time = np.arange(boundaries[:, -1].max())
        stage_index = (time[None, :, None] >= boundaries[:, None, :]).sum(-1)
        fraction = np.array([*stages, 0])[stage_index]
        pieces.append(np.where(fraction > 0, 4 * group[:, None] + fraction, 0))
    return np.concatenate(pieces, axis=1)


def scan(area, priority=None):
    """Return time of maximum change in each excursion, finalized only upon closure."""
    batch, length = area.shape
    rows = np.arange(batch)
    rank = area if priority is None else priority
    best = np.full(batch, -np.inf)
    peak = np.zeros(batch, dtype=int)
    count = np.zeros(batch, dtype=int)
    found = []
    for t in range(length):
        changed = area[:, t] >= 12
        closed = (~changed) & np.isfinite(best)
        if closed.any():
            while len(found) <= count[closed].max():
                found.append(np.full(batch, -1))
            for index in np.unique(count[closed]):
                mask = closed & (count == index)
                found[index][rows[mask]] = peak[mask]
            count[closed] += 1
        improved = changed & (rank[:, t] > best)
        peak[improved] = t
        best = np.where(changed, np.maximum(best, rank[:, t]), -np.inf)
    return np.stack(found, axis=1) if found else np.empty((batch, 0), dtype=int)


def sufficient(area, xy, valid, tolerance=None):
    keep = valid.copy()
    refs = np.zeros_like(xy)
    maxima = np.zeros_like(area)
    sites = np.zeros(len(area), dtype=int)
    rows = np.arange(len(area))
    for j in range(area.shape[1]):
        dist = np.linalg.norm(refs - xy[:, j:j+1], axis=-1)
        dist = np.where(np.arange(area.shape[1]) < sites[:, None], dist, np.inf)
        nearest = dist.argmin(1)
        fresh = dist[rows, nearest] > 12
        idx = np.where(fresh, sites, nearest)
        prior = maxima[rows, idx]
        minimum = .8 * prior if tolerance is None else prior - tolerance
        keep[:, j] &= area[:, j] >= minimum
        # Keep the centroid of the most complete observation at this site.
        better = valid[:, j] & (area[:, j] > maxima[rows, idx])
        refs[rows[better], idx[better]] = xy[better, j]
        maxima[rows[better], idx[better]] = area[better, j]
        sites += fresh & valid[:, j]
    return keep


def forecast(values, locations, valid, params):
    inputs = np.concatenate((values[:, :, None], locations / 32), axis=-1)
    x = torch.from_numpy(features(inputs, valid))
    result = predict(torch.from_numpy(params), x, 'learn').numpy()
    return np.where(valid.any(1), result, 0.)


def metrics(pred, labels):
    direct = (abs(pred - labels) < .5).reshape(-1, 2)
    delta = pred[1::2] - pred[::2]
    return [direct.mean(), direct.all(1).mean(), (abs(delta - 1) < .5).mean()]


@torch.inference_mode()
def run(root, learned=None, tolerance=None):
    stable = [(tuple(2*j+n-1 for j,n in zip(sites, counts, strict=True)), stock)
              for counts,sites,_,stock in histories()]
    panels = [('stable', stable), ('revised', [r for pair in schedule() for r in pair])]
    weights = np.load(root.parent / 'revisit-gate/results/weights.npz')
    records, trace, writes, ids = {}, {}, {}, []
    for camera in range(4):
        folder = root / 'held' if learned is not None else root
        data = np.load(folder / f'cell-{camera}.npz')
        for k, ident in enumerate(data['ids']):
            layout = 16 * camera + k
            ids.append(int(ident))
            area, xy = data['area'][k], data['xy'][k]
            for task, rows in panels:
                for anchor in (1, 2):
                    schedules = [make_histories(rows, anchor, (layout+2*d)%4,
                                 (layout//4+2*d)%5, task == 'revised') for d in (0,1)]
                    seq, labels, _ = [np.concatenate(v) for v in zip(*schedules, strict=True)]
                    partial_sites = (layout + np.arange(len(seq))//2) % 4
                    full = 4*(seq+1)
                    for mode in ('full', 'prefix', 'suffix'):
                        frames = playback(seq, partial_sites, mode, np.random.default_rng(ident))
                        times = scan(area[frames])
                        valid = times >= 0
                        selected = np.take_along_axis(frames, times.clip(0), axis=1)
                        keep = sufficient(area[selected], xy[selected], valid)
                        regular = (selected%4 == 0) & (selected > 0) & valid
                        # Separately audit the inserted visit and any ordinary openings mistaken for half views.
                        partial_kept = np.zeros(len(seq), dtype=bool)
                        if mode != 'full':
                            slot = np.zeros(len(seq), dtype=int) if mode == 'prefix' else valid.sum(1)-1
                            sample = np.arange(len(seq))
                            partial_kept = (slot >= 0) & keep[sample, slot.clip(0)]
                        key = f'{task}_{anchor}_{mode}'
                        trace.setdefault(key, []).append([regular.sum()/seq.size,
                            float(np.mean(valid.sum(1) == (5 if mode == 'full' else 6))),
                            float(partial_kept.mean())])
                        for arm, indices, mask in [('oracle', full, np.ones_like(full,dtype=bool)),
                                                  ('unfiltered', selected, valid), ('filtered', selected, keep)]:
                            for seed in (0, 1):
                                pred = forecast(data[f'v{seed}'][k][indices], xy[indices], mask,
                                                weights[f'{seed}_supplement'])
                                name = f'{seed}_{key}_{arm}'
                                records.setdefault(name, []).append(metrics(pred, labels))
                        if learned is not None:
                            for (seed, arm), all_quality in learned.items():
                                quality = all_quality[layout]
                                timing = scan(area[frames], quality[frames])
                                seen = timing >= 0
                                index = np.take_along_axis(frames, timing.clip(0), axis=1)
                                policies = [('all', seen), ('trusted', seen & (quality[index] >= .8))]
                                slots = np.arange(seen.shape[1])[None,:]
                                inserted = np.zeros_like(seen)
                                if mode != 'full':
                                    pos = 0 if mode == 'prefix' else (seen.sum(1)-1)[:,None]
                                    inserted = seen & (slots == pos)
                                if tolerance is not None and arm == 'future':
                                    policies.extend([('relative', sufficient(quality[index],xy[index],seen,tolerance[str(seed)])),
                                                     ('drop_inserted', seen & ~inserted)])
                                for suffix, mask in policies:
                                    pred = forecast(data[f'v{seed}'][k][index], xy[index], mask,
                                                    weights[f'{seed}_supplement'])
                                    name = f'{seed}_{key}_{arm}_{suffix}'
                                    records.setdefault(name, []).append(metrics(pred, labels))
                                    writes.setdefault(name, []).append([
                                        float(((~mask)&(seen&~inserted)).sum()/seq.size),
                                        float((mask&inserted).sum()/len(seq))])
    base = 407 if tolerance is not None else 405 if learned is not None else 403
    assert len(set(ids)) == 64 and all(i//1000000 == base for i in ids)
    rd = draws(4, 16, base*1000+311)
    def summarize(bank, names):
        return {key: {n: describe(col, rd) for n,col in zip(names, np.array(v).T, strict=True)}
                for key,v in bank.items()}
    summary = summarize(records, ['direct', 'joint', 'unit'])
    diagnostics = summarize(trace, ['full_frames_per_expected', 'correct_event_count', 'inserted_partial_kept'])
    gates = {}
    for key, scores in summary.items():
        expected = '_filtered' if learned is None else '_future_trusted'
        if tolerance is not None:
            expected = '_future_relative'
        if key.endswith(expected):
            oracle = key.removesuffix(expected) + '_oracle'
            loss = np.array(records[oracle])[:,1] - np.array(records[key])[:,1]
            scores['joint_loss_to_oracle'] = describe(loss, rd)
            gates[key] = bool(scores['direct'][0] >= .85 and scores['joint'][0] >= .75
                              and scores['unit'][0] >= .75 and loss.mean() <= .05)
    effects = {}
    if learned is not None:
        for seed in (0,1):
            gains = []
            for task, _ in panels:
                for anchor in (1,2):
                    prefix = f'{seed}_{task}_{anchor}_suffix_'
                    gains.append(np.array(records[prefix+'future_trusted'])[:,1] -
                                 np.array(records[prefix+'filtered'])[:,1])
            effect = describe(np.mean(gains,axis=0), rd)
            effects[f'{seed}_suffix_gain'] = effect
            if tolerance is None:
                gates[f'{seed}_suffix_gain'] = effect[0] >= .10 and effect[1] > 0
    if tolerance is not None:
        for key in gates:
            prefix = key.removesuffix('relative')
            effects[key+'_minus_absolute'] = describe(np.array(records[key])[:,1] -
                                                     np.array(records[prefix+'trusted'])[:,1],rd)
    np.savez_compressed(root/'layouts.npz', ids=ids, **records, **trace, **{'writes_'+k:v for k,v in writes.items()})
    (root/'summary.json').write_text(json.dumps(dict(systems=summary, diagnostics=diagnostics,
                                     writes=summarize(writes,['regular_rejected','partial_kept']), gates=gates, effects=effects, qualify=all(gates.values())), indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    run(parser.parse_args().root)
