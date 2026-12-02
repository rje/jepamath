"""Predict a hidden ending from measured opening stock, load and direction."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

ARMS = ('paired', 'shuffled', 'single')


class StockPredictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(3, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, 1))
        self.register_buffer('input_mean', torch.zeros(3))
        self.register_buffer('input_scale', torch.ones(3))
        self.register_buffer('target_mean', torch.zeros(()))
        self.register_buffer('target_scale', torch.ones(()))

    def forward(self, measured):
        normalized = (measured-self.input_mean)/self.input_scale
        return self.layers(normalized).squeeze(-1)*self.target_scale+self.target_mean


def train(data, output):
    path = data/'measured.npz'
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest == Path(__file__).with_name('direct-stock-inputs.sha256').read_text().strip()
    output.mkdir(parents=True, exist_ok=True)
    with np.load(path) as src:
        x, y, shuffled, single = [torch.as_tensor(src[k], device='cuda') for k in ('x','y','shuffled_y','single')]
    summary = {}
    for seed in (0,1):
        for arm_index,arm in enumerate(ARMS):
            torch.manual_seed(3105+seed)
            rng = torch.Generator(device='cuda').manual_seed(4191+seed)
            measured = x[seed,single] if arm == 'single' else x[seed]
            target = y[seed,single] if arm == 'single' else (shuffled[seed] if arm == 'shuffled' else y[seed])
            net = StockPredictor().cuda()
            net.input_mean.copy_(measured.mean(0))
            net.input_scale.copy_(measured.std(0,unbiased=False).clamp_min(.0001))
            net.target_mean.copy_(target.mean())
            net.target_scale.copy_(target.std(unbiased=False).clamp_min(.0001))
            optimizer = torch.optim.Adam(net.parameters(),lr=.002)
            offset = (seed*len(ARMS)+arm_index)*2500
            for step in range(1,2501):
                idx = torch.randint(len(target),(64,),generator=rng,device='cuda')
                residual = (net(measured[idx])-target[idx])/net.target_scale
                loss = residual.square().mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                if step % 250 == 0:
                    assert torch.isfinite(loss)
                    print('operator_step',offset+step,float(loss.detach()),flush=True)
            with torch.no_grad():
                errors = (net(measured)-target).abs()
                summary[f'{seed}-{arm}'] = dict(visible_teaching_mae=float(errors.mean()),examples=len(target))
            torch.save(net.cpu().state_dict(),output/f'{seed}-{arm}.pt')
    (output/'fit.json').write_text(json.dumps(dict(sha256=digest,summary=summary),indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data',type=Path);parser.add_argument('output',type=Path)
    args=parser.parse_args();train(args.data,args.output)
