"""Learn a static inventory from RGB placement-history targets."""
import argparse
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from torch import nn

SLOTS = 10
WIDTH = 48
BOUNDS = np.array([95, 127], dtype=np.float32)


def align(points, target):
    d = cdist(target, points)
    _, ix = linear_sum_assignment(np.minimum(d, 6.001) + 1e-8 * d)
    return ix, np.clip(target - points[ix], -6, 6)


class Bank:
    def __init__(self, data, seed, shuffle):
        self.rows = json.loads((data / 'files.json').read_text())
        self.fit = [i for i, r in enumerate(self.rows) if r['split'] == 'fit']
        self.cal = [i for i, r in enumerate(self.rows) if r['split'] == 'cal']
        with np.load(data / 'data.npz') as z:
            self.x = [z[f'{i}_{seed}_x'] for i in range(len(self.rows))]
            self.p = [z[f'{i}_{seed}_p'] for i in range(len(self.rows))]
            self.t = {i: z[f'{i}_t'] for i in self.fit + self.cal}
        train_x = np.concatenate([self.x[i] for i in self.fit])
        self.mean = train_x.mean(0)
        self.std = np.maximum(train_x.std(0), 1e-4)
        self.x = [np.clip((x - self.mean) / self.std, -10, 10) for x in self.x]
        targets = self.t.copy()
        if shuffle:
            groups = defaultdict(list)
            for i in self.fit:
                r = self.rows[i]
                groups[r['cam'], r['n']].append(i)
            for group in groups.values():
                for i, j in zip(group, group[1:] + group[:1]):
                    assert self.rows[i]['seq'] != self.rows[j]['seq']
                    targets[i] = self.t[j]
        self.teach = {i: align(self.p[i], targets[i]) for i in self.fit}

    def batch(self, ids, device, rng=None, flips=None):
        size = max(len(self.p[i]) for i in ids)
        x = np.zeros((len(ids), size, self.x[0].shape[1] + 2), np.float32)
        valid = np.zeros((len(ids), size), bool)
        labels = []
        for b, i in enumerate(ids):
            pos = self.p[i].copy()
            n = len(pos)
            order = rng.permutation(n) if rng is not None else np.arange(n)
            flip = flips[b] if flips is not None else rng is not None and rng.random() < .5
            if flip:
                pos[:, 1] = BOUNDS[1] - pos[:, 1]
            x[b, :n, :-2] = self.x[i][order]
            x[b, :n, -2:] = pos[order] / BOUNDS * 2 - 1
            valid[b, :n] = True
            if i in self.teach:
                ix, offset = self.teach[i]
                offset = offset.copy()
                if flip:
                    offset[:, 1] *= -1
                labels.append((np.argsort(order)[ix], offset))
        return torch.tensor(x, device=device), torch.tensor(valid, device=device), labels


class ObjectBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.cross = nn.MultiheadAttention(WIDTH, 4, batch_first=True)
        self.self_attn = nn.MultiheadAttention(WIDTH, 4, batch_first=True)
        self.norms = nn.ModuleList([nn.LayerNorm(WIDTH) for _ in range(3)])
        self.ff = nn.Sequential(nn.Linear(WIDTH, WIDTH * 2), nn.GELU(), nn.Linear(WIDTH * 2, WIDTH))

    def forward(self, slots, candidates, valid):
        update = self.cross(slots, candidates, candidates, key_padding_mask=~valid, need_weights=False)[0]
        slots = self.norms[0](slots + update)
        update = self.self_attn(slots, slots, slots, need_weights=False)[0]
        slots = self.norms[1](slots + update)
        return self.norms[2](slots + self.ff(slots))


class Reader(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(dim, WIDTH), nn.GELU(), nn.Linear(WIDTH, WIDTH), nn.LayerNorm(WIDTH))
        self.slots = nn.Parameter(torch.randn(SLOTS, WIDTH) * .2)
        self.blocks = nn.ModuleList([ObjectBlock(), ObjectBlock()])
        self.query = nn.Linear(WIDTH, WIDTH)
        self.key = nn.Linear(WIDTH, WIDTH)
        self.null = nn.Linear(WIDTH, 1)
        self.slot_delta = nn.Linear(WIDTH, 16)
        self.region_delta = nn.Linear(WIDTH, 16)
        self.delta = nn.Linear(16, 2)

    def forward(self, x, valid):
        candidates = self.encode(x)
        slots = self.slots.expand(len(x), -1, -1)
        for block in self.blocks:
            slots = block(slots, candidates, valid)
        score = self.query(slots) @ self.key(candidates).transpose(1, 2) / WIDTH**.5
        score = score.masked_fill(~valid[:, None, :], -1e4)
        logits = torch.cat([score, self.null(slots)], dim=-1)
        joint = self.slot_delta(slots)[:, :, None] + self.region_delta(candidates)[:, None]
        return logits, 6 * self.delta(F.gelu(joint)).tanh()


def objective(logits, offsets, labels):
    batch, slots, classes = logits.shape
    device = logits.device
    ix = np.zeros((batch, slots), np.int64)
    truth = np.zeros((batch, slots, 2), np.float32)
    for b, (idx, delta) in enumerate(labels):
        ix[b, :len(idx)] = idx
        truth[b, :len(idx)] = delta
    ix = torch.as_tensor(ix, device=device)[:, None].expand(-1, slots, -1)
    truth = torch.as_tensor(truth, device=device)[:, None].expand(-1, slots, -1, -1)
    logp = logits.log_softmax(-1)
    loc = offsets.gather(2, ix[..., None].expand(-1, -1, -1, 2))
    regression = F.smooth_l1_loss(loc / 6, truth / 6, reduction='none').mean(-1)
    cost = -logp.gather(2, ix) + .35 * logp[..., -1:] + regression
    matrices = cost.detach().cpu().numpy()
    perm = np.full((batch, slots), -1, dtype=np.int64)
    for b, (indices, _) in enumerate(labels):
        s, t = linear_sum_assignment(matrices[b, :, :len(indices)])
        perm[b, s] = t
    perm = torch.as_tensor(perm, device=device)
    matched = perm >= 0
    target = perm.clamp_min(0)[..., None]
    assigned = ix.gather(2, target).squeeze(-1)
    assigned = torch.where(matched, assigned, classes - 1)
    ce = -logp.gather(2, assigned[..., None]).squeeze(-1)
    weight = torch.where(matched, 1., .35)
    return ((ce * weight).sum() + (regression.gather(2, target).squeeze(-1) * matched).sum()) / weight.sum()


@torch.no_grad()
def predict(model, bank, device):
    out = []
    for start in range(0, len(bank.rows), 12):
        ids = list(range(start, min(start + 12, len(bank.rows))))
        x, valid, _ = bank.batch(ids, device)
        logits, offsets = model(x, valid)
        val, idx = logits[..., :-1].max(-1)
        delta = offsets.gather(2, idx[..., None, None].expand(-1, -1, 1, 2)).squeeze(2)
        margin = (val - logits[..., -1]).cpu().numpy()
        for b, i in enumerate(ids):
            points = np.clip(bank.p[i][idx[b].cpu().numpy()] + delta[b].cpu().numpy(), 0, BOUNDS)
            out.append((margin[b], points))
    return out


def exact(pred, target):
    if len(pred) != len(target):
        return False
    if not len(target):
        return True
    d = cdist(pred, target)
    i, j = linear_sum_assignment((d > 6).astype(float))
    return bool((d[i, j] <= 6).all())


def fit(data, out, device, seed, control, steps):
    torch.manual_seed(seed + 1401)
    rng = np.random.default_rng(1401 + seed)
    bank = Bank(data, seed, control)
    model = Reader(bank.x[0].shape[1] + 2).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=.0005)
    arm = f'{seed}-' + ('shuffled' if control else 'faithful')
    curves = []
    start = time.monotonic()
    for step in range(1, steps + 1):
        ids = rng.choice(bank.fit, 12, replace=False)
        x, valid, labels = bank.batch(ids, device, rng)
        opt.zero_grad(set_to_none=True)
        loss = objective(*model(x, valid), labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        if step % 100 == 0 or step == steps:
            curves.append([step, float(loss.detach()), round(time.monotonic() - start, 2)])
            print('operator_step', (seed * 2 + int(control)) * steps + step, arm, curves[-1], flush=True)
    model.eval()
    outputs = predict(model, bank, device)
    def selected(i, m):
        margins, points = outputs[i]
        return points[margins > m]
    def score(ids, m):
        return sum(exact(selected(i, m), bank.t[i]) for i in ids)
    calibration = [(score(bank.cal, m), m) for m in np.arange(-2., 2.01, .5)]
    _, margin = max(calibration)
    small = [i for i in bank.fit if bank.rows[i]['n'] <= 4]
    result = dict(arm=arm, steps=steps, curve=curves, calibration=calibration, margin=margin,
                  fit_through_four=[score(small, margin), len(small)], cal=[score(bank.cal, margin), len(bank.cal)],
                  points=[selected(i, margin).tolist() for i in range(len(outputs))])
    torch.save(dict(model=model.state_dict(), mean=torch.from_numpy(bank.mean), std=torch.from_numpy(bank.std), margin=margin), out / f'{arm}.pt')
    path = out / f'{arm}.json'
    path.write_text(json.dumps(result))
    (out / f'{arm}.sha256').write_text(hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('data', type=Path)
    ap.add_argument('out', type=Path)
    ap.add_argument('--steps', type=int, default=3000)
    ap.add_argument('--device', default='cuda')
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    for seed in (0, 1):
        for control in (False, True):
            fit(args.data, args.out, args.device, seed, control, args.steps)
