"""Fine-tune a native appearance reader with matched connector-coat exposures."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import torch

from dense_motion.appearance_lesson_fit import augment, inputs, model, save, verify

STEPS = 8000
ARMS = ('tray', 'varied')


def prepare(root):
    for panel in (483, 484):
        result = json.loads((root.parent/f'mark-verified-pairs-{panel}'/'final.json').read_text())
        assert all(s['qualified'] for s in result['seeds'].values())
    dest = root/'upload'
    dest.mkdir(exist_ok=True)
    prior = root.parent/'painted-appearance'
    stats = {}
    audits = [json.loads((root/f'audit-{c}.json').read_text())['checks'] for c in range(4)]
    complete = sum(a['complete_layouts'] for a in audits)
    assert complete >= .95*96
    for s in (0, 1):
        ids, matched, pictures = [], [], []
        for c in range(4):
            f = np.load(root/f'{c}.npz')
            p = f['pairs']
            p = p[p[:, 1] == s]
            x = np.load(root/f'paired-{c}-{s}.npz')['pictures']
            assert len(x) == len(p)
            ids.extend(f['ids'])
            matched.extend(p)
            pictures.extend(x)
        ids = np.asarray(ids)
        assert len(ids) == len(set(ids)) == 96 and (ids//1000000 == 485).all()
        p = np.array(matched)
        agree = (p[:, 6] == p[:, 7]) & (p[:, 6] == p[:, 8])
        assert agree.mean() >= .95
        pics, p = np.array(pictures)[agree], p[agree]
        y = p[:, 7].astype(np.float32)
        assert min((y == cl).sum() for cl in (0, 1)) >= 100
        groups = [[np.flatnonzero((p[:, 0] == ident) & (y == cl)) for cl in (0, 1)] for ident in ids]
        counts = np.array([[len(ix) for ix in group] for group in groups])
        table = np.zeros((*counts.shape, counts.max()), np.int32)
        for i, group in enumerate(groups):
            for cl, ix in enumerate(group):
                table[i, cl, :len(ix)] = ix
        with np.load(prior/'upload'/f'{s}.npz') as replay:
            np.savez_compressed(dest/f'{s}.npz', pictures=pics, y=y, table=table, count=counts,
                                replay=replay['replay'], prior_y=replay['prior_y'].astype(np.float32))
        shutil.copy(prior/'results'/f'{s}-varied-8000.pt', dest/f'{s}-start.pt')
        stats[s] = dict(layouts=len(ids), complete=complete, matched=len(agree), agreed=len(p),
                        joined=int((y == 0).sum()), separate=int((y == 1).sum()), empty_strata=int((counts == 0).sum()))
    (root/'coverage.json').write_text(json.dumps(stats, indent=2)+'\n')
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(dest.iterdir())}
    assert len(hashes) == 4
    Path(__file__).with_name('connector-coat-lock.json').write_text(json.dumps(hashes, indent=2)+'\n')


def train(root, out):
    verify(root, 'connector-coat-lock.json')
    out.mkdir(exist_ok=True, parents=True)
    for s in (0, 1):
        b = np.load(root/f'{s}.npz')
        raw = torch.from_numpy(b['pictures']).cuda()
        views = inputs(raw.flatten(0, 1), 'full').reshape(raw.shape)
        replay = inputs(torch.from_numpy(b['replay']).cuda(), 'full')
        y, prior = [torch.from_numpy(b[k]).cuda() for k in ('y', 'prior_y')]
        count, table = b['count'], b['table']
        for arm_i, arm in enumerate(ARMS):
            if (out/f'{s}-{arm}-{STEPS}.pt').exists():
                continue
            net = model().cuda()
            net.load_state_dict(torch.load(root/f'{s}-start.pt', map_location='cpu', weights_only=True))
            opt = torch.optim.AdamW(net.parameters(), lr=.00015)
            rng = np.random.default_rng(485101+s)
            for step in range(1, STEPS+1):
                groups = rng.integers(len(count), size=64)
                cl = rng.permutation(64)%2
                size = count[groups, cl]
                ix = table[groups, cl, (rng.random(64)*size).astype(int)]
                coat = arm_i*(rng.permutation(64)%2)
                keep = size > 0
                rep = rng.integers(len(replay), size=32)
                x = torch.cat((views[ix[keep], coat[keep]], replay[rep]))
                label = torch.cat((y[ix[keep]], prior[rep]))
                flip = torch.from_numpy(rng.random((2, len(x))) < .5).cuda()
                loss = torch.nn.functional.binary_cross_entropy_with_logits(net(augment(x, flip)).flatten(), label)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                if step%500 == 0:
                    assert torch.isfinite(loss)
                    print('coat_step', (s*2+arm_i)*STEPS+step, s, arm, float(loss.detach()), flush=True)
                if step in (2000, STEPS):
                    save(out/f'{s}-{arm}-{step}.pt', net.state_dict())


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    p.add_argument('out', nargs='?', type=Path)
    a = p.parse_args()
    train(a.root, a.out) if a.out else prepare(a.root)
