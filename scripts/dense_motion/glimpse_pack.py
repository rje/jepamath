"""Freeze real observed glimpse features and future visual targets on disjoint layouts."""
import argparse
from collections import Counter
from pathlib import Path
import json
import numpy as np
import torch
from dense_motion.profile_transfer import matched
from dense_motion.three_covers import build, Reject, window, FrozenModels, load, partition, hidden


@torch.inference_mode()
def main(root, c, split, *, checkpoint_root=None, arm="thin", target=None):
    model = FrozenModels(root.parent)
    dirs = np.load(root.parent / 'stock-invariance/results/directions.npz')
    nets = [load(checkpoint_root or root.parent / 'thin-motion', s, arm) for s in range(2)]
    four = split in ('four', 'confirmation')
    target = target or root
    target.mkdir(parents=True, exist_ok=True)
    data = {}
    rejected = Counter()
    for rank in range(24 if split == 'upload' else 16):
        for attempt in range(500):
            sid = {'upload':386, 'held':387, 'update':388, 'transfer':389, 'four':390, 'confirmation':395}[split]*1000000 + c*200000 + rank*1000 + attempt
            try:
                z = build(sid, c, rank, places=4 if four else 3)
                break
            except Reject as exc:
                rejected[str(exc)] += 1
        else:
            raise RuntimeError((rank,rejected))
        data.setdefault('ids', []).append(sid)
        data.setdefault('xy', []).append(np.array(z['centers'])/32)
        if four:
            data.setdefault('max_rgb_difference', []).append(z['cull_rgb_diff'])
            if rank == 0:
                np.savez_compressed(target/f'example-{c}.npz', **z)
        ims = z['glimpses']
        change = abs(ims.astype(np.int16)-z['closed']).max(-1)>10
        for s,net in enumerate(nets):
            regs = [partition(x,window(z))[0] for x in net(torch.from_numpy(ims)).numpy()]
            kept = [m[(m & mask).sum((1,2)) >= .5*m.sum((1,2))] for m,mask in zip(regs,change,strict=True)]
            features = hidden(ims,z,s,model,regions=kept)
            if four:
                physical = [m[:1+i%2] for i,m in enumerate(z['truth'])]
                h = hidden(ims,z,s,model,regions=physical)
                data.setdefault(f'verified{s}', []).append(np.stack([v.sum(0) for v in h]) @ dirs[f'resize{s}'])
                data.setdefault(f'complete{s}', []).append([len(a)==len(b) and matched(a,b).all() for a,b in zip(kept,physical,strict=True)])
            future = hidden(z['future'],z,s,model,net)
            for key,items in [('visible',features),('future',future)]:
                data.setdefault(f'{key}{s}', []).append(np.stack([x.sum(0) for x in items]) @ dirs[f'resize{s}'])
    dest = target/("four" if four else split)
    dest.mkdir(exist_ok=True)
    np.savez_compressed(dest/f'{c}.npz',**data)
    (target/f'{split}-{c}.json').write_text(json.dumps(dict(rejected=dict(rejected), layouts=len(data['ids']))))
if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('cell',type=int)
    p.add_argument('split',choices=['upload','held','update','transfer','four'])
    a=p.parse_args()
    main(a.root,a.cell,a.split)
