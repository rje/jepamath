"""Future-image supervision for detecting completed views under a retracting plate."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from dense_motion.three_covers import build, Reject
from dense_motion.shutter_pack import run as measure


def pack(root, camera, train, test_base=405):
    base, n = (404, 24) if train else (test_base, 16)
    folder = root / ('upload' if train else 'held')
    folder.mkdir(exist_ok=True, parents=True)
    ids, crops, scores, failures = [], [], [], Counter()
    for rank in range(n):
        for attempt in range(500):
            ident = base*1000000 + camera*200000 + rank*1000 + attempt
            try:
                z = build(ident, camera, rank, places=4, shutters=True)
                break
            except Reject as exc:
                failures[str(exc)] += 1
        else:
            raise RuntimeError((camera, rank, failures))
        ids.append(ident)
        ims = z['stages']
        changes = np.abs(ims.astype(np.int16)-z['closed']).max(-1) > 10
        inputs, targets = [], []
        for j in range(8):
            for t in range(4):
                points = np.argwhere(changes[j,t])
                center = points.mean(0) if len(points) else np.array([64,64])
                y,x = np.clip(np.rint(center).astype(int)-24, 0, 80)
                region = np.s_[y:y+48, x:x+48]
                current = ims[j,t][region]
                ref = ims[j,-1][region]
                error = np.abs(current.astype(np.int16)-ref).mean()
                targets.append(np.exp(-error/3))
                inputs.append(np.concatenate((current, z['closed'][region]), axis=-1))
        crops.append(inputs)
        scores.append(targets)
    np.savez_compressed(folder/f'{camera}.npz', ids=ids, crops=np.asarray(crops), quality=scores)
    (folder/f'render-{camera}.json').write_text(json.dumps(dict(rejected=dict(failures))))
    if not train:
        measure(folder, camera, base=base)
        with np.load(folder/f'cell-{camera}.npz') as measured:
            np.testing.assert_array_equal(ids, measured['ids'])


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('camera',type=int)
    p.add_argument('--train',action='store_true')
    p.add_argument('--test-base',type=int,default=405)
    a=p.parse_args()
    pack(a.root,a.camera,a.train,a.test_base)
