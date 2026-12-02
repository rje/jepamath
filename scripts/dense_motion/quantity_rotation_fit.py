"""Test object substitutions as additional training for the existing crop reader."""
import json
from pathlib import Path
import sys
import numpy as np
import torch
from torch.nn import functional as F
from dense_motion.quantity_crop_presence import CropReader, tensor_images


def jitter(images, flips, gain):
    flips = torch.as_tensor(flips, device=images.device)[:, None, None, None]
    scale = torch.as_tensor(gain, dtype=images.dtype, device=images.device)
    return (torch.where(flips, images.flip([-1]), images) * scale).clamp(0, 1)


def train(folder, out):
    out.mkdir(parents=True, exist_ok=True)
    real = np.load(folder / 'real.npz')
    scenes = tensor_images(real['frames']).cuda()
    queries = tensor_images(real['crops']).cuda()
    target, present, points = real['target'], real['present'], real['point']
    positives, negatives = np.flatnonzero(present), np.flatnonzero(~present)
    bank = np.load(folder / 'train-pairs.npz')
    boards = tensor_images(bank['frames'].reshape(-1, 96, 128, 3)).cuda()
    pictures = tensor_images(bank['queries'].reshape(-1, 25, 25, 3)).cuda()
    material = bank['points'].reshape(-1, 2)
    num_configs = len(material) // 2
    progress = 0
    for seed in (0, 1):
        for arm in ('aligned', 'shuffled', 'real'):
            model = CropReader().cuda()
            model.load_state_dict(torch.load(folder / f'start-{seed}.pt', weights_only=True))
            opt = torch.optim.AdamW(model.parameters(), lr=.0005)
            rng = np.random.default_rng(20340 + seed)
            history = []
            for step in range(2400):
                idx = np.r_[rng.choice(positives, 8), rng.choice(negatives, 8)]
                extra = np.r_[rng.choice(positives, 8), rng.choice(negatives, 8)]
                configs = rng.choice(num_configs, 4, replace=False)
                shift = rng.integers(1, 4)
                if arm == 'real':
                    idx = np.r_[idx, extra]
                    q, f, p, yes = queries[idx], scenes[target[idx]], points[idx], present[idx]
                else:
                    source = np.roll(configs, shift) if arm == 'shuffled' else configs
                    qa = 2 * np.repeat(source, 4) + np.tile([0, 0, 1, 1], 4)
                    ta = 2 * np.repeat(configs, 4) + np.tile([0, 1, 0, 1], 4)
                    q = torch.cat([queries[idx], pictures[qa]])
                    f = torch.cat([scenes[target[idx]], boards[ta]])
                    p = np.concatenate([points[idx], material[ta]])
                    yes = np.r_[present[idx], np.tile([True, False, False, True], 4)]
                flip_q, flip_f = rng.random((2, 32)) < .5
                gain_q, gain_f = rng.uniform(.9, 1.1, size=(2, 32, 3, 1, 1))
                field = model(jitter(q, flip_q, gain_q), jitter(f, flip_f, gain_f)).flatten(1)
                loc = p[yes].copy()
                loc[:, 1] = np.where(flip_f[yes], 127 - loc[:, 1], loc[:, 1])
                y, x = np.rint(loc.T / 4).astype(int)
                cells = torch.as_tensor(y.clip(0, 23) * 32 + x.clip(0, 31), device=f.device)
                flags = torch.as_tensor(yes, device=f.device)
                loss = F.cross_entropy(field[flags], cells) + F.binary_cross_entropy_with_logits(field.max(1).values, flags.float())
                opt.zero_grad()
                loss.backward()
                opt.step()
                progress += 1
                if (step + 1) % 200 == 0:
                    history.append([step + 1, float(loss.detach())])
                    print('operator_step', progress, flush=True)
            torch.save(model.cpu().state_dict(), out / f'{seed}-{arm}.pt')
            (out / f'{seed}-{arm}-curve.json').write_text(json.dumps(history))


if __name__ == '__main__':
    train(Path(sys.argv[1]), Path(sys.argv[2]))
