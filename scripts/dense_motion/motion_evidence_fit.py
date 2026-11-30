"""Teach a track-only motion veto with matched interventions and legacy replay."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import binary_cross_entropy_with_logits

from dense_motion.binding_curves_fit import BindingModel, save
from dense_motion.crowded_binding_fit import permutation
from dense_motion.direction_curriculum_fit import verify


def prepare(root):
    for source in (root, root.parent/'motion-veto-pilot'):
        metrics = json.loads((source/'final.json').read_text())
        assert all(not metrics[str(seed)]['rejected'] for seed in (0, 1))
    upload = root/'upload'
    upload.mkdir(exist_ok=True)
    for seed in (0, 1):
        blocks, keys, classes, replay, labels = [], [], [], [], []
        for c in range(4):
            with np.load(root/f'{c}.npz') as table, np.load(root/f'tracks-{c}-{seed}.npz') as tracks:
                rows = table['rows']
                rows = rows[rows[:, 1] == seed]
                layouts = table['layouts']
                eligible = np.isin(rows[:, 0], layouts[layouts[:, 2] == 1, 0])
                eligible &= (rows[:, 7:] == rows[:, 5, None]).all(1)
                eligible &= (rows[:, 5] == 0) | (rows[:, 6] >= .75)
                assert len(rows) == len(tracks['x'])
                blocks.append(tracks['x'][eligible])
                keys.append(rows[eligible, 0].astype(int))
                classes.append(rows[eligible, 5].astype(int))
            with np.load(root.parent/'turn-nudge/upload'/f'{c}-{seed}.npz') as old:
                valid = np.isfinite(old['y'])
                replay.append(old['x'][valid])
                labels.append(old['y'][valid])
        np.savez_compressed(upload/f'{seed}.npz', x=np.concatenate(blocks), ids=np.concatenate(keys),
                            y=np.concatenate(classes), replay=np.concatenate(replay), labels=np.concatenate(labels))
        state = torch.load(root.parent/'turn-nudge/results'/f'{seed}-both.pt', map_location='cpu', weights_only=True)
        save(upload/f'{seed}.pt', state['motion'])
    checks = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(upload.iterdir()) if p.is_file()}
    Path(__file__).with_name('motion-evidence-lock.json').write_text(json.dumps(checks, indent=2)+'\n')


def draws(ids, labels):
    # Sample a physical class and then uniformly among layouts where that class is observed.
    tables = []
    for y in (0, 1):
        group = [np.flatnonzero((ids == i) & (labels == y)) for i in np.unique(ids[labels == y])]
        sizes = np.array([len(x) for x in group])
        table = np.zeros((len(group), max(sizes)), dtype=int)
        for i, ix in enumerate(group):
            table[i, :len(ix)] = ix
        tables.append((sizes, table))
    return tables


def batch(rng, tables, x, replay, labels):
    rows = np.zeros(64, int)
    y = rng.integers(2, size=64)
    for k, (sizes, table) in enumerate(tables):
        use = y == k
        layout = rng.integers(len(sizes), size=use.sum())
        rows[use] = table[layout, rng.integers(sizes[layout])]
    twin, direction = rng.integers(2, size=(2, 64))
    old = rng.integers(len(replay), size=32)
    tracks = torch.cat((x[rows, twin, direction], replay[old]))
    a, b = torch.from_numpy(rng.random((2, 96)) < .5).to(x.device)
    targets = [torch.cat((torch.as_tensor(t, dtype=torch.float32, device=x.device), labels[old])) for t in (y, y*twin)]
    return permutation(tracks, a, b), targets


def train(root, out):
    verify(root, 'motion-evidence-lock.json')
    out.mkdir(exist_ok=True, parents=True)
    for seed in (0, 1):
        with np.load(root/f'{seed}.npz') as data:
            tables = draws(data['ids'], data['y'])
            x, replay, labels = (torch.from_numpy(data[k]).float().cuda() for k in ('x', 'replay', 'labels'))
        initial = torch.load(root/f'{seed}.pt', map_location='cpu', weights_only=True)
        for arm, name in enumerate(('shared', 'evidence')):
            if (out/f'{seed}-{name}-8000.pt').is_file():
                continue
            torch.manual_seed(496000+seed)
            rng = np.random.default_rng(496001+seed)
            net = BindingModel('raw').cuda()
            net.load_state_dict(initial)
            optimizer = torch.optim.AdamW(net.parameters(), lr=.00015)
            for step in range(1, 8001):
                tracks, targets = batch(rng, tables, x, replay, labels)
                loss = binary_cross_entropy_with_logits(net(tracks).flatten(), targets[arm])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                if step % 500 == 0:
                    assert torch.isfinite(loss)
                    print('evidence_step', (2*seed+arm)*8000+step, seed, name, float(loss.detach()), flush=True)
                if step in (2000, 8000):
                    save(out/f'{seed}-{name}-{step}.pt', net.state_dict())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('out', type=Path, nargs='?')
    args = parser.parse_args()
    if args.out is None:
        prepare(args.root)
    else:
        train(args.root, args.out)
