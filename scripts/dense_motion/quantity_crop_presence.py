"""Learn cross-view object localization with an explicit absent response."""
from pathlib import Path
import sys
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class CropReader(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 24, 5, 2, 2), nn.GroupNorm(4, 24), nn.SiLU(),
            nn.Conv2d(24, 32, 3, 2, 1), nn.GroupNorm(4, 32), nn.SiLU(),
            nn.Conv2d(32, 48, 3, 1, 1), nn.GroupNorm(6, 48), nn.SiLU(),
            nn.Conv2d(48, 48, 3, 1, 1),
        )
        self.log_scale = nn.Parameter(torch.tensor(2.7))
        self.threshold = nn.Parameter(torch.tensor(.5))

    def forward(self, query, scene):
        patch = self.encoder(query)
        descriptor = F.normalize(patch[:, :, 3, 3], dim=1)
        field = F.normalize(self.encoder(scene), dim=1)
        similarity = (descriptor[:, :, None, None] * field).sum(1)
        return self.log_scale.clamp(0, 4).exp() * (similarity - self.threshold)


def tensor_images(rgb):
    return torch.from_numpy(rgb).permute(0, 3, 1, 2).contiguous().float().div_(255)


def train(folder, out):
    out.mkdir(parents=True, exist_ok=True)
    d = np.load(folder / 'train.npz')
    frames = tensor_images(d['frames']).cuda()
    crops = tensor_images(d['crops']).cuda()
    present = d['present']
    wrong, target, locations = d["wrong"], d["target"], d["point"]
    positive, negative = np.flatnonzero(present), np.flatnonzero(~present)
    progress = 0
    for seed in (0, 1):
        for arm in ('aligned', 'shuffled'):
            rng = np.random.default_rng(20300 + seed)
            torch.manual_seed(20300 + seed)
            model = CropReader().cuda()
            opt = torch.optim.AdamW(model.parameters(), lr=.001)
            history = []
            for step in range(1200):
                idx = np.r_[rng.choice(positive, 16), rng.choice(negative, 16)]
                qidx = wrong[idx] if arm == 'shuffled' else idx
                q, f = crops[qidx], frames[target[idx]]
                flip_q, flip_f = rng.random((2, 32)) < .5

                def jitter(x, flip):
                    flip = torch.as_tensor(flip, device=x.device)[:, None, None, None]
                    gain = torch.as_tensor(rng.uniform(.9, 1.1, size=(len(x), 3, 1, 1)), device=x.device, dtype=x.dtype)
                    return (torch.where(flip, x.flip([-1]), x) * gain).clamp(0, 1)

                field = model(jitter(q, flip_q), jitter(f, flip_f)).flatten(1)
                points = locations[idx[:16]].copy()
                points[:, 1] = np.where(flip_f[:16], 127 - points[:, 1], points[:, 1])
                y, x = np.rint(points.T / 4).astype(int)
                cells = torch.as_tensor(y.clip(0, 23) * 32 + x.clip(0, 31), device=f.device)
                flag = torch.as_tensor(present[idx], dtype=f.dtype, device=f.device)
                loss = F.cross_entropy(field[:16], cells) + F.binary_cross_entropy_with_logits(field.max(1).values, flag)
                opt.zero_grad()
                loss.backward()
                opt.step()
                progress += 1
                if (step + 1) % 100 == 0:
                    history.append(dict(step=step + 1, loss=float(loss.detach())))
                    print('operator_step', progress, flush=True)
            torch.save(model.cpu().state_dict(), out / f'{seed}-{arm}.pt')
            (out / f'{seed}-{arm}-curve.json').write_text(json.dumps(history))


if __name__ == '__main__':
    train(Path(sys.argv[1]), Path(sys.argv[2]))
