"""Compare forward and direction-balanced practice on identical matched physical targets."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import torch
from torch.nn.functional import binary_cross_entropy_with_logits

from dense_motion.temporal_connection_fit import reader, read, save, verify

ARMS = ('forward', 'balanced')
END = 8000
LOCK = 'direction-practice-lock.json'


def prepare(root):
    dest = root / 'upload'
    dest.mkdir(exist_ok=True)
    summary = {}
    for seed in (0, 1):
        b = read(root / 'train', seed)
        ids, keys, x, y = (b[k] for k in ('ids', 'key', 'x', 'y'))
        assert len(ids) == len(set(ids)) == 192 and (ids // 1000000 == 468).all()
        assert len(np.unique(keys, axis=0)) == len(y) == len(x)
        assert x.shape == (len(y), 2, 251) and np.isfinite(x).all() and set(y) == {0., 1.}
        pools = [np.flatnonzero((keys[:, 0] == ident) & (keys[:, 1] == g)) for ident in ids for g in range(3)]
        count = np.array([len(pool) for pool in pools])
        assert (count > 0).mean() >= .95
        table = np.zeros((len(count), count.max()), np.int32)
        for i, pool in enumerate(pools):
            table[i, :len(pool)] = pool
        audits = [json.loads((root / 'train' / f'audit-{c}.json').read_text()) for c in range(4)]
        totals = np.sum([j['counts'][seed] for j in audits], axis=0)
        regimes = []
        for g, (f, r, matched) in enumerate(totals):
            labels = y[keys[:, 1] == g]
            assert len(labels) == matched and min((labels == 0).sum(), labels.sum()) >= 100
            regimes.append(dict(forward=int(f), reverse=int(r), matched=int(matched),
                                joined=int((labels == 0).sum()), separate=int(labels.sum())))
        summary[seed] = dict(regimes=regimes, empty_cells=[[int(ids[i//3]),int(i%3)] for i in np.flatnonzero(count == 0)])
        np.savez_compressed(dest / f'{seed}.npz', x=x, y=y.astype(np.float32), pool=table, count=count)
        shutil.copyfile(root.parent/'temporal-connection'/'results'/f'{seed}-temporal-8000.pt', dest/f'{seed}-start.pt')
    (root/'coverage.json').write_text(json.dumps(summary, indent=2)+'\n')
    digests = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(dest.iterdir())}
    assert set(digests) == {'0.npz', '1.npz', '0-start.pt', '1-start.pt'}
    Path(__file__).with_name(LOCK).write_text(json.dumps(digests, indent=2)+'\n')


def fit(folder, out):
    verify(folder, LOCK)
    out.mkdir(exist_ok=True, parents=True)
    for seed in (0, 1):
        b = np.load(folder / f'{seed}.npz')
        x, y = [torch.from_numpy(b[k]).cuda() for k in ('x', 'y')]
        pool, count = b['pool'], b['count']
        for j, arm in enumerate(ARMS):
            if (out / f'{seed}-{arm}-{END}.pt').exists():
                continue
            rng = np.random.default_rng(468913 + seed)
            flip = np.random.default_rng(468735 + seed)
            net = reader().cuda()
            net.load_state_dict(torch.load(folder / f'{seed}-start.pt', weights_only=True))
            opt = torch.optim.AdamW(net.parameters(), lr=.0003)
            for step in range(1, END + 1):
                cells = rng.integers(len(count), size=96)
                ix = pool[cells, (rng.random(96) * count[cells]).astype(int)]
                direction = flip.integers(2, size=96) if arm == 'balanced' else 0
                batch = x[ix, direction]
                base = 4 * torch.maximum(batch[:,0], batch[:,6])
                logits = base + net(batch).flatten()
                losses = binary_cross_entropy_with_logits(logits, y[ix], reduction='none')
                loss = (losses * torch.as_tensor(count[cells] > 0, device=x.device)).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                if step % 500 == 0:
                    assert torch.isfinite(loss)
                    print('direction_step', (seed * 2 + j) * END + step, seed, arm, float(loss.detach()), flush=True)
                if step in (2000, END):
                    save(out / f'{seed}-{arm}-{step}.pt', net.state_dict())


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    p.add_argument('out', nargs='?', type=Path)
    a = p.parse_args()
    if a.out:
        fit(a.root, a.out)
    else:
        prepare(a.root)
