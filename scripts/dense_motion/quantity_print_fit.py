"""Learn visual card identity from temporally corresponding views."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def encoder():
    return nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.SiLU(), nn.MaxPool2d(2),
                         nn.Conv2d(16, 32, 3, padding=1), nn.SiLU(), nn.MaxPool2d(2),
                         nn.Conv2d(32, 32, 3, padding=1), nn.SiLU(), nn.Flatten(),
                         nn.Linear(32 * 7 * 7, 64))


def fit(source, out):
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if digest != Path(__file__).with_name('print-tracks.sha256').read_text().strip():
        raise ValueError('Unexpected track bank')
    with np.load(source) as z:
        patches = torch.as_tensor(z['patches'], device='cuda')
    boards, cards, frames = patches.shape[:3]
    card = torch.arange(cards, device='cuda')[None, :]
    target = card.expand(16, -1).reshape(-1)
    out.mkdir(parents=True, exist_ok=True)
    torch.backends.cudnn.allow_tf32 = True
    logs = []
    for seed in (0, 1):
        for control in (False, True):
            torch.manual_seed(seed)
            model = encoder().cuda().to(memory_format=torch.channels_last)
            optimizer = torch.optim.Adam(model.parameters(), lr=.001)
            sample = torch.Generator(device='cuda').manual_seed(876 + seed)
            shuffle = torch.Generator(device='cuda').manual_seed(1876 + seed)
            for step in range(1, 3001):
                board = torch.randint(boards, (16, 1), generator=sample, device='cuda')
                left = torch.randint(frames, (16, cards), generator=sample, device='cuda')
                offset = torch.randint(1, frames, left.shape, generator=sample, device='cuda')
                right = (left + offset) % frames
                a = patches[board, card, left]
                b = patches[board, card, right]
                if control:
                    order = torch.rand((16, cards), generator=shuffle, device='cuda').argsort(1)
                    b = b[torch.arange(16, device='cuda')[:, None], order]
                pair = torch.cat((a, b)).reshape(-1, 1, 28, 28).float().div_(255)
                emb = F.normalize(model(pair.to(memory_format=torch.channels_last)), dim=-1)
                u, v = emb.reshape(2, 16, cards, -1)
                score = u @ v.transpose(1, 2) / .1
                loss = (F.cross_entropy(score.flatten(0, 1), target) +
                        F.cross_entropy(score.transpose(1, 2).reshape(-1, cards), target)) * .5
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                if step % 500 == 0:
                    if not torch.isfinite(loss):
                        raise ValueError('Nonfinite training loss')
                    print('operator_step', (2 * seed + control) * 3000 + step, flush=True)
            name = 'shuffled' if control else 'tracked'
            torch.save(model.cpu().state_dict(), out / f'{seed}-{name}.pt')
            logs.append(dict(seed=seed, control=name, final_loss=float(loss.detach())))
    (out / 'fit.json').write_text(json.dumps(dict(sha256=digest, rows=logs), indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('source', type=Path)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    fit(args.source, args.out)
