"""Train a current-view verifier with matched, unrelated or absent visual memory."""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from dense_motion.quantity_bowl_student import network as patch_network


def network():
    model = patch_network()
    model[0] = nn.Conv2d(6, 24, 5, stride=2)
    return model


def combine(current, reference, unrelated, arm):
    second = {'matched': reference, 'shuffled': unrelated, 'current': current,
              'arrival': reference, 'replay': reference, 'replay-current': current}[arm]
    return torch.cat((current, second), dim=1)


def other_episodes(indices, source, pool, rng):
    return np.array([rng.choice(pool[(source[pool] == source[i]) & (pool != i)]) for i in indices])


def fit(data, device, seed, group, arm, steps):
    pixels = torch.as_tensor(data['rgb'], device=device).permute(0,1,4,2,3).float().div_(127.5).sub_(1)
    source = data['src']
    train = np.flatnonzero(data['fold'] == group)
    held = np.flatnonzero(data['fold'] != group)
    torch.manual_seed(seed + 103*group)
    rng = np.random.default_rng(seed + 103*group + 729)
    model = network().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.001)
    for _ in range(steps):
        indices = np.concatenate([rng.choice(train[source[train] == s],24) for s in sorted(set(source))])
        peers = other_episodes(indices,source,train,rng)
        # Each spatial example supplies both its genuine negative and its deposited positive.
        e = np.tile(indices,2)
        label = np.repeat([0,1],len(indices))
        if arm in ('arrival', 'replay', 'replay-current'):
            # Draw the same episodes, early views and augmentations in all replay-study arms.
            early = rng.integers(0, 2, len(indices))
            reverse = rng.permutation(len(indices))[:len(indices)//2]
            current_time = np.concatenate([1-early, np.full(len(indices),2)])
            reference_time = np.tile(early,2)
            if arm in ('replay', 'replay-current'):
                reference_time[reverse] = 2
            x = combine(pixels[e,current_time], pixels[e,reference_time], None, arm)
        else:
            x = combine(pixels[e,label+1],pixels[e,0],pixels[np.tile(peers,2),0],arm)
        x = torch.rot90(x,int(rng.integers(4)),(2,3))
        if rng.integers(2):
            x=x.flip((3,))
        # Apply identical photometric variation to current and reference within each pair.
        gain = torch.as_tensor(rng.uniform(.86,1.14,(len(e),1,1,1)),device=device,dtype=x.dtype)
        bias = torch.as_tensor(rng.uniform(-.08,.08,(len(e),3,1,1)),device=device,dtype=x.dtype).repeat(1,2,1,1)
        logits = model(((x+1)*gain-1+bias).clamp(-1,1)).flatten()
        loss = F.binary_cross_entropy_with_logits(logits,torch.as_tensor(label,device=device,dtype=x.dtype))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        peers=other_episodes(held,source,held,rng)
        scores=model(combine(pixels[held,1],pixels[held,0],pixels[peers,0],arm)).flatten().cpu().numpy()
    return model,scores


def run(data_dir,out,device='cuda',steps=220,replay=False):
    out.mkdir(parents=True,exist_ok=True)
    data=np.load(data_dir/'triples.npz')
    progress=0
    for seed in (0,1):
        arms = ('arrival','replay','replay-current') if replay else ('current','matched','shuffled')
        for arm in arms:
            for fold in (0,1):
                model,empty=fit(data,device,seed,fold,arm,steps)
                stem=f'{seed}-{arm}-{fold}'
                torch.save(model.state_dict(),out/(stem+'.pt'))
                np.save(out/(stem+'.npy'),empty)
                progress+=1
                print('bowl_step',progress,flush=True)


if __name__=='__main__':
    parser=ArgumentParser();parser.add_argument('data',type=Path);parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--replay', action='store_true')
    args=parser.parse_args();run(args.data,args.out,replay=args.replay)
