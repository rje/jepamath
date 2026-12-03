"""Learn an unordered match from visual introductions to a whole target scene."""
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from dense_motion.quantity_crop_presence import CropReader


class GalleryReader(nn.Module):
    def __init__(self):
        super().__init__()
        self.appearance = CropReader()

    def forward(self, query, scene):
        batch, count = query.shape[:2]
        before, after = query.flatten(0, 1).unbind(1)
        features = self.appearance.encoder(after)
        changed = (after - before).abs().amax(1, keepdim=True)
        weights = F.adaptive_avg_pool2d(changed, features.shape[-2:])
        descriptor = F.normalize((features * weights).sum((-2, -1)), dim=1)
        target = F.normalize(self.appearance.encoder(scene), dim=1)
        score = descriptor.reshape(batch, count, -1) @ target.flatten(2)
        return self.appearance.log_scale.clamp(0, 4).exp() * (score - self.appearance.threshold)


def objective(scores, points):
    batch, count, _ = scores.shape
    present = points[..., 0] >= 0
    gx, gy = (points.float() / 4).round().long().unbind(-1)
    cells = gy.clamp(0, 23) * 32 + gx.clamp(0, 31)
    rows, queries = present.nonzero(as_tuple=True)
    loss = F.binary_cross_entropy_with_logits(scores.amax(-1), present.float())
    if len(rows):
        location = F.cross_entropy(scores[rows, queries], cells[rows, queries])
        ownership = F.cross_entropy(scores.transpose(1, 2)[rows, cells[rows, queries]], queries)
        loss = loss + location + .5 * ownership
    return loss


def train(folder, out):
    out.mkdir(parents=True, exist_ok=True)
    with np.load(folder / 'train.npz') as bank:
        galleries = torch.from_numpy(bank['query']).cuda().permute(0, 1, 2, 5, 3, 4)
        pictures = torch.from_numpy(bank['image']).cuda().permute(0, 3, 1, 2)
        coordinates = torch.from_numpy(bank['points']).cuda().long()
    progress = 0
    for seed in (0, 1):
        control = np.stack([np.random.default_rng(53021 + 1000 * seed + g).permutation(8)
                            for g in range(len(galleries))])
        permutation = torch.from_numpy(control).cuda()
        for arm in ('faithful', 'shuffle'):
            torch.manual_seed(41673 + seed)
            model = GalleryReader().cuda()
            opt = torch.optim.AdamW(model.parameters(), lr=.001)
            for step in range(2400):
                ids = torch.randint(len(pictures), (12,), device='cuda')
                q = galleries[ids // 2].float() / 255
                scene = pictures[ids].float() / 255
                pts = coordinates[ids].clone()
                if arm == 'shuffle':
                    pts = pts.gather(1, permutation[ids // 2, :, None].expand(-1, -1, 2))
                qflip = torch.rand(12, 8, 1, 1, 1, 1, device='cuda') < .5
                qgain = .9 + .2 * torch.rand(12, 8, 1, 3, 1, 1, device='cuda')
                q = (torch.where(qflip, q.flip((-1,)), q) * qgain).clamp(0, 1)
                flip = torch.rand(12, device='cuda') < .5
                scene = torch.where(flip[:, None, None, None], scene.flip((-1,)), scene)
                scene = (scene * (.9 + .2 * torch.rand(12, 3, 1, 1, device='cuda'))).clamp(0, 1)
                pts[..., 0] = torch.where(flip[:, None] & (pts[..., 0] >= 0), 127 - pts[..., 0], pts[..., 0])
                loss = objective(model(q, scene), pts)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                progress += 1
                if progress % 100 == 0:
                    print('operator_step', progress, 'loss', float(loss.detach()), flush=True)
            torch.save(model.cpu().state_dict(), out / f'{seed}-{arm}.pt')


if __name__ == '__main__':
    train(Path(sys.argv[1]), Path(sys.argv[2]))
