"""Compare one versus all witnessed instances of a demonstrated product."""
from pathlib import Path
import json
import sys

import numpy as np
import torch
from torch.nn import functional as F

from dense_motion.quantity_crop_presence import CropReader


def labels(coords, choices, all_copies):
    batch, slots, _ = coords.shape
    target = torch.zeros((batch, 24, 32), device=coords.device)
    keep = coords[:, :, 0] >= 0
    if not all_copies:
        keep = keep & (torch.arange(slots, device=coords.device)[None] == choices[:, None])
    row, slot = keep.nonzero(as_tuple=True)
    x, y = coords[row, slot].T
    target[row, y // 4, x // 4] = 1
    return target


def point_loss(field, target):
    positive = target.flatten(1)
    logits = field.flatten(1)
    n = positive.sum(1)
    pos = (F.softplus(-logits) * positive).sum(1) / n.clamp_min(1)
    negative = F.softplus(logits) * (1 - positive)
    # Hard negatives prevent a large collection of easy background pixels from dominating.
    neg = (negative.topk(32, dim=1).values.mean(1) + negative.mean(1)) / 2
    return ((pos + neg) / (1 + (n > 0).float())).mean()


def fit(folder, output):
    output.mkdir(exist_ok=True, parents=True)
    with np.load(folder / 'train.npz') as bank:
        images, queries = [torch.from_numpy(bank[k]).to('cuda').permute(0,3,1,2) for k in ('images','queries')]
        coords = torch.from_numpy(bank['coords']).long().cuda()
    by_n = (coords[:,:,0]>=0).sum(1).cpu().numpy()
    total_steps = 2400
    for si, seed in enumerate((0,1)):
        for ai, arm in enumerate(('single','all')):
            final=output/f'{seed}-{arm}.pt'
            if final.exists():
                checked=CropReader()
                checked.load_state_dict(torch.load(final,map_location='cpu',weights_only=True))
                continue
            torch.manual_seed(86070+seed)
            rng=np.random.default_rng(86070+seed)
            model=CropReader().cuda()
            optimizer=torch.optim.AdamW(model.parameters(),lr=.001)
            losses=[]
            for step in range(1,total_steps+1):
                ids=rng.integers(len(images),size=32)
                pick=rng.integers(np.maximum(1,by_n[ids]))
                chosen=torch.from_numpy(pick).cuda()
                target=labels(coords[ids],chosen,arm=='all')
                field=model(queries[ids].float()/255,images[ids].float()/255)
                loss=point_loss(field,target)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                if step%200==0:
                    losses.append([step,float(loss.detach())])
                    print('operator_step',(2*si+ai)*total_steps+step,flush=True)
            temp=final.with_suffix('.partial')
            torch.save(model.cpu().state_dict(),temp)
            temp.replace(final)
            (output/f'{seed}-{arm}-curve.json').write_text(json.dumps(losses))


if __name__=='__main__':
    fit(Path(sys.argv[1]),Path(sys.argv[2]))
