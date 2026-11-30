"""Pair native observations of the same filmed training target at opposite endpoints."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from dense_motion.temporal_connection_data import build_chain, freeze_scene, networks, paints, REGIMES, Reject
from dense_motion.departure_forecast_data import queries
from dense_motion.temporal_connection_fit import tensors


def endpoints(film):
    reverse = dict(film, movies=film['movies'][:, ::-1].copy(),
                   cap_masks=film['track_masks'][:, -1], departures=film['end_departures'])
    for w in range(8):
        np.testing.assert_array_equal(queries(film, w)[1], queries(reverse, w)[1])
    return film, reverse


def keyed(caps, record):
    _, pairs, motion, labels, _, masks, available, features = record
    if not pairs:
        return {}, 0
    overlap = (masks[:, None] & caps).sum((2, 3))
    valid = (2 * overlap >= masks.sum((1, 2))[:, None]) & (2 * overlap >= caps.sum((1, 2)))
    owners = np.where(valid.sum(1) == 1, valid.argmax(1), -1)
    obs, _ = tensors(dict(motion=motion, available=available, features=features))
    rows = {}
    for i, (a, b) in enumerate(pairs):
        u, v = sorted((int(owners[a]), int(owners[b])))
        if u < 0 or u == v or not np.isfinite(labels[i]):
            continue
        key = (u, v)
        rows[key] = None if key in rows else (obs[i].numpy(), labels[i])
    return {k: v for k, v in rows.items() if v is not None}, len(pairs)


@torch.inference_mode()
def collect(root, cell):
    out = root / 'train'
    out.mkdir(parents=True, exist_ok=True)
    systems = [networks(root.parent / 'mixed-paint-lesson', seed, False) for seed in (0, 1)]
    banks = [dict(key=[], x=[], y=[]) for _ in systems]
    ids, rejects = [], Counter()
    counts = np.zeros((2, 3, 3), int)
    for rank in range(48):
        rng = np.random.default_rng(468913 + 100 * cell + rank)
        scale, strength = rng.uniform(.75, 1.25), rng.uniform(.35, 1)
        _, patterns = paints(cell + 37, rank)
        paint = (None, patterns[rank % 2], patterns[2 + rank % 2])[(rank + cell) % 3]
        shape = ('straight', 'bend')[(rank // 3 + cell) % 2]
        for attempt in range(1000):
            ident = 468000000 + cell * 200000 + rank * 1000 + attempt
            try:
                films = [endpoints(build_chain(ident, cell, rank, scale, touch, 4, graph=shape,
                                   nudge=nudge, nudge_scale=strength, paint_override=paint,
                                   cap_evidence=True, track_evidence=True, end_departures=True))
                         for touch, nudge in REGIMES[:3]]
                break
            except Reject as error:
                rejects[str(error)] += 1
        else:
            raise RuntimeError((cell, rank, rejects))
        ids.append(ident)
        for seed, (detector, motion, appearance) in enumerate(systems):
            bank = banks[seed]
            for regime, scenes in enumerate(films):
                views = [freeze_scene(z, detector, motion, appearance['start']) for z in scenes]
                for w, records in enumerate(zip(*views, strict=True)):
                    (forward, n), (reverse, m) = [keyed(z['cap_masks'][w], rec)
                                                 for z, rec in zip(scenes, records, strict=True)]
                    keys = sorted(forward.keys() & reverse.keys())
                    counts[seed, regime] += [n, m, len(keys)]
                    for pair in keys:
                        x, y = forward[pair]
                        other, target = reverse[pair]
                        assert y == target
                        bank['key'].append([ident, regime, w, *pair])
                        bank['x'].append([x, other])
                        bank['y'].append(y)
        print(cell, rank, ident, sum(rejects.values()), flush=True)
    for seed, bank in enumerate(banks):
        np.savez_compressed(out / f'{cell}-{seed}.npz', ids=ids, **bank)
    (out / f'audit-{cell}.json').write_text(json.dumps(dict(ids=ids, counts=counts.tolist(), rejects=rejects)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('cell', type=int)
    args = parser.parse_args()
    collect(args.root, args.cell)
