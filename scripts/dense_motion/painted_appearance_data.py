"""Matched native RGB pair crops with independent, filmed departure labels in each paint."""
import argparse
from collections import Counter
from pathlib import Path
import json

import numpy as np
import torch

from dense_motion.close_pair_paint_data import color
from dense_motion.close_pair_paint_fit import DenseMotion
from dense_motion.four_cap_transfer import build_chain, observed_pairs, patches, Reject


@torch.inference_mode()
def collect(root, cell):
    folder = root / 'train'
    folder.mkdir(parents=True, exist_ok=True)
    detectors = []
    for seed in (0, 1):
        det = DenseMotion().eval()
        src = root.parent / 'close-pair-paint/results' / f'{seed}-crossed-6000.pt'
        det.load_state_dict(torch.load(src, map_location='cpu', weights_only=True))
        detectors.append(det)
    banks = [dict(key=[], patch=[], varied=[], y=[]) for _ in detectors]
    audit = [Counter() for _ in detectors]
    rejects = Counter()
    ids = []
    for rank in range(48):
        rng = np.random.default_rng(456193 + cell * 100 + rank)
        scale = rng.uniform(.75, 1.25)
        shape = ('straight', 'bend')[(rank + cell) % 2]
        paint = color(cell, rank)
        for attempt in range(1000):
            ident = 456000000 + cell * 200000 + rank * 1000 + attempt
            try:
                views = [build_chain(ident, cell, rank, scale, False, 4, graph=shape,
                                     paint_override=p) for p in (None, paint)]
                break
            except Reject as err:
                rejects[str(err)] += 1
        else:
            raise RuntimeError((cell, rank, rejects))
        ids.append(ident)
        familiar, varied = views
        np.testing.assert_array_equal(familiar['empty'], varied['empty'])
        for seed, (det, bank) in enumerate(zip(detectors, banks, strict=True)):
            for world, row in enumerate(observed_pairs(familiar, det, return_masks=True)):
                _, pairs, _, native, labels, _, masks = row
                if not pairs:
                    continue
                frame = varied['movies'][world, 0]
                gone = abs(frame.astype(np.int16) - varied['departures'][world]).max(-1) > 10
                flags = (masks[:, None] & gone).sum((-1, -2)) >= .5 * masks.sum((-1, -2))[:, None]
                centers = np.stack([np.argwhere(m).mean(0) for m in masks])
                repainted = patches(centers, pairs, frame, varied['empty'])
                for i, (a,b) in enumerate(pairs):
                    audit[seed]['candidates'] += 1
                    if flags[a].sum() != 1 or flags[b].sum() != 1 or not np.isfinite(labels[i]):
                        audit[seed]['unreadable'] += 1
                        continue
                    other = int(flags[a].argmax() != flags[b].argmax())
                    if other != labels[i]:
                        audit[seed]['disagree'] += 1
                        continue
                    audit[seed][('joined','separate')[other]] += 1
                    bank['key'].append([ident, world, a, b])
                    bank['patch'].append(native[i])
                    bank['varied'].append(repainted[i])
                    bank['y'].append(other)
        print(cell, rank, ident, flush=True)
    for seed, bank in enumerate(banks):
        assert set(np.asarray(bank['key'])[:,0]) == set(ids)
        assert set(bank['y']) == {0,1}
        np.savez_compressed(folder / f'{cell}-{seed}.npz', ids=ids, **bank)
    (folder / f'audit-{cell}.json').write_text(json.dumps(dict(ids=ids, counts=audit, rejects=rejects))+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('cell', type=int)
    args = parser.parse_args()
    collect(args.root, args.cell)
