"""Fit local classifiers of carried and newly settled pixels using replay-derived targets."""
from pathlib import Path
import argparse
import hashlib
import json

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class LocalEvidence(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(117, 96), nn.GELU(), nn.Linear(96, 48), nn.GELU(),
                                 nn.Linear(48, 1))

    def forward(self, pixels):
        pixels = pixels.reshape(-1, 13, 6).float() / 255
        rgb, reference = pixels.split(3, dim=-1)
        x = torch.cat((rgb,reference,rgb-reference),dim=-1)
        return self.net(x.flatten(1)).squeeze(-1)


def fit(data, seed, column, destination):
    torch.manual_seed(9543+seed)
    models = nn.ModuleDict({key:LocalEvidence() for key in data}).cuda()
    generator = torch.Generator(device='cuda').manual_seed(2567+seed)
    optimizer = torch.optim.AdamW(models.parameters(), lr=.001)
    losses = []
    for step in range(3000):
        loss = torch.zeros((), device='cuda')
        for key,(rgb,labels) in data.items():
            indices = torch.randint(len(rgb), (1024,), device='cuda', generator=generator)
            loss = loss + F.binary_cross_entropy_with_logits(models[key](rgb[indices]),labels[indices,column].float())
        optimizer.zero_grad();loss.backward();optimizer.step()
        if step==2199:
            for group in optimizer.param_groups:
                group['lr'] = .0003
        if (step+1)%500==0:
            losses.append(float(loss))
            print('witness_step',6000*seed+3000*column+step+1,flush=True)
    tmp=destination.with_suffix('.tmp')
    torch.save(dict(weights=models.state_dict(),losses=losses),tmp)
    tmp.replace(destination)


def read_training(root):
    manifest=json.loads((root/'fit-panel.json').read_text())
    assert len(manifest)==len({r['seed'] for r in manifest})==128
    tensors={k:[] for k in ('flight_x','flight_y','ending_x','ending_y')}
    for row in manifest:
        path=root/row['file']
        if hashlib.sha256(path.read_bytes()).hexdigest()!=row['sha256']:
            raise ValueError('Training examples changed')
        with np.load(path) as z:
            for k,parts in tensors.items():
                parts.append(z[k])
    joined={k:torch.as_tensor(np.concatenate(parts),device='cuda') for k,parts in tensors.items()}
    return {k:(joined[k+'_x'],joined[k+'_y']) for k in ('flight','ending')}


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('dest',type=Path)
    a=p.parse_args();a.dest.mkdir(exist_ok=True,parents=True)
    data=read_training(a.source)
    for seed in (0,1):
        for col,arm in enumerate(('paired','shuffled')):
            path=a.dest/f'{arm}{seed}.pt'
            if path.exists():
                row=torch.load(path,weights_only=True,map_location='cpu')
                nn.ModuleDict({key:LocalEvidence() for key in data}).load_state_dict(row['weights'])
                if len(row['losses'])!=6 or not np.isfinite(row['losses']).all():
                    raise ValueError('Invalid restored fit')
            else:fit(data,seed,col,path)
