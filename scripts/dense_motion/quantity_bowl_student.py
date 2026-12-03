"""Train a shared current-RGB patch classifier from matched robot exposures."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def network():
    return nn.Sequential(
        nn.Conv2d(3, 24, 5, stride=2), nn.SiLU(),
        nn.Conv2d(24, 32, 3, stride=2), nn.SiLU(),
        nn.Conv2d(32, 32, 3), nn.SiLU(),
        nn.Conv2d(32, 24, 5), nn.SiLU(), nn.Conv2d(24, 1, 1),
    )


def images(data, name, device):
    return torch.from_numpy(data[name]).to(device).permute(0, 1, 4, 2, 3).float().div_(127.5).sub_(1)


def batch(bank, indices, assigned, rng, device, vary_color=False):
    # First 48 pairs are positive teacher points versus their exact earlier location.
    # The rest are additional opening patches across either bowl, including rims.
    e = rng.choice(indices, 48)
    b = bank['bowl'][e]
    xy = bank['target'][e] + rng.integers(-3, 4, (48, 2))
    other = rng.choice(indices, 32)
    other_bowl = rng.integers(0, 2, 32)
    angle = rng.uniform(0, 2*np.pi, 32)
    radius = 42*np.sqrt(rng.uniform(size=32))
    offsets = np.round(np.stack([np.cos(angle), np.sin(angle)], axis=1)*radius[:, None]).astype(int)
    centers = np.concatenate((xy, xy, offsets+64))
    xx = torch.as_tensor(centers[:, 0], device=device)[:, None, None] + bank['grid'][None, None, :]
    yy = torch.as_tensor(centers[:, 1], device=device)[:, None, None] + bank['grid'][None, :, None]
    # Index in NHWC form so only the selected 33x33 windows are materialized.
    scene = np.concatenate((np.full(48, 2), rng.integers(0, 2, 48), rng.integers(0, 2, 32)))
    e_all = np.concatenate((e, e, other))
    b_all = np.concatenate((b, b, other_bowl))
    def index(a):
        return torch.as_tensor(a, device=device)[:, None, None]
    patches = bank['rgb'][index(scene), index(e_all), index(b_all), yy, xx].permute(0, 3, 1, 2)
    patches = torch.rot90(patches, int(rng.integers(4)), dims=(2, 3))
    if rng.random()<0.5:
        patches = patches.flip((3,))
    if vary_color:
        channels = rng.permutation(3).tolist()
        retained = 0.0 if rng.random() < 0.25 else float(rng.uniform())
        patches = patches[:, channels]
        gray = patches.mean(dim=1, keepdim=True)
        patches = gray + retained * (patches - gray)
    gain = torch.as_tensor(rng.uniform(.83, 1.17, (len(patches), 1, 1, 1)), dtype=torch.float32, device=device)
    shift = torch.as_tensor(rng.uniform(-.08,.08,(len(patches),3,1,1)), dtype=torch.float32, device=device)
    patches = ((patches+1)*gain-1+shift).clamp(-1, 1)
    y = np.concatenate((assigned[e], 1-assigned[e], np.zeros(32)))
    return patches, torch.as_tensor(y, device=device, dtype=torch.float32)


@torch.no_grad()
def scan(model, crops, places):
    n = len(crops)
    heat = model(crops.flatten(0,1)).flatten(1)
    assert heat.shape == (n*2, 25*25)
    coords = (np.indices((25,25))[::-1].reshape(2,-1).T*4+16).copy()
    offset = coords-64
    points = places.reshape(n*2,1,2)+offset
    valid = ((offset**2).sum(1)<=42**2) & ((points>=0)&(points<[320,240])).all(2)
    scores, locs = heat.masked_fill(~torch.as_tensor(valid, device=heat.device), -torch.inf).max(dim=1)
    ii = locs.cpu().numpy()
    return scores.cpu().numpy().reshape(n,2), points[np.arange(n*2),ii].reshape(n,2,2)


def fit(bank, indices, assigned, seed, steps, device, vary_color=False):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed+1309)
    model = network().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=.0015, weight_decay=.001)
    for step in range(steps):
        x,y = batch(bank, indices, assigned, rng, device, vary_color)
        logits = model(x).reshape_as(y)
        loss = F.binary_cross_entropy_with_logits(logits, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return model.eval()


def run(data_dir, out, steps, device, vary_color=False):
    out.mkdir(exist_ok=True, parents=True)
    dev = np.load(data_dir/'develop.npz')
    test = np.load(data_dir/'confirm.npz')
    rgb = torch.stack([images(dev,k,device) for k in ('opening','t20','t95')])
    bank = dict(rgb=rgb.permute(0,1,2,4,5,3),bowl=dev['bowl'],target=dev['target'],grid=torch.arange(-16,17,device=device))
    shards = dev['shard']
    keys = sorted(set(shards))
    assert len(dev['ids'])==52 and len(keys)==6 and len(set(dev['ids'])&set(test['ids']))==0
    test_frames = {t:images(test,'t'+str(t),device) for t in (20,95)}
    count = 0
    for seed in (0,1):
        swapped=np.random.default_rng(seed+61099).permutation(np.arange(len(shards))%2)
        for arm in ('aligned','shuffle'):
            assigned=np.ones(len(shards),dtype=int) if arm=='aligned' else swapped
            calibration=[]
            for key in keys:
                train=np.flatnonzero(shards!=key); hold=np.flatnonzero(shards==key)
                model=fit(bank,train,assigned,seed,steps,device,vary_color)
                # Every calibration image is from a withheld recording shard at an empty opening.
                for j in (0,1):
                    s,_=scan(model,rgb[j,hold],dev['xy'][hold])
                    calibration.extend(s.ravel().tolist())
                count+=1;print('bowl_step',count,flush=True)
            threshold=float(np.quantile(calibration,.98,method='higher'))
            model=fit(bank,np.arange(len(shards)),assigned,seed,steps,device,vary_color)
            predictions=[]
            for t,frames in test_frames.items():
                scores,points=scan(model,frames,test['xy'])
                for e,ss,pp in zip(test['ids'],scores,points,strict=True):
                    for b,score,point in zip(('green','blue'),ss,pp,strict=True):
                        p=point.astype(int).tolist()
                        predictions.append(dict(ep=int(e),time=t,bowl=b,score=float(score),maximum=p,point=p if score>threshold else None))
            name=f'{seed}-{arm}'
            torch.save(model.state_dict(),out/(name+'.pt'))
            target=out/(name+'.json')
            target.write_text(json.dumps(dict(threshold=threshold,calibration=calibration,predictions=predictions)))
            target.with_suffix('.sha256').write_text(sha256(target.read_bytes()).hexdigest())
            count+=1;print('bowl_step',count,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('data',type=Path);parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--steps',type=int,default=240);parser.add_argument('--device',default='cuda')
    parser.add_argument('--vary-color', action='store_true')
    args=parser.parse_args();run(args.data,args.out,args.steps,args.device,args.vary_color)
