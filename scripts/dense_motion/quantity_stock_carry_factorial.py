"""Compare activation and linear opening-stock carry on a frozen physical curriculum."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from dense_motion.quantity_direct_stock import StockPredictor

ARMS = ('raw_relu', 'carry_tanh', 'carry_relu', 'carry_shuffled')


class CarryPredictor(StockPredictor):
    def __init__(self, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.separate = arm.startswith('carry')
        if arm != 'carry_tanh':
            self.layers[1] = nn.ReLU()
            self.layers[3] = nn.ReLU()
        if self.separate:
            self.carry = nn.Parameter(torch.zeros(()))

    def forward(self, measured):
        x = (measured - self.input_mean) / self.input_scale
        if self.separate:
            cargo = torch.cat((torch.zeros_like(x[..., :1]), x[..., 1:]), dim=-1)
            value = self.carry * x[..., 0] + self.layers(cargo).squeeze(-1)
        else:
            value = self.layers(x).squeeze(-1)
        return value * self.target_scale + self.target_mean


def fit(x, y, seed, arm, offset):
    torch.manual_seed(3105 + seed)
    gen = torch.Generator(device=x.device).manual_seed(4191 + seed)
    net = CarryPredictor(arm).to(x.device)
    net.input_mean.copy_(x.mean(0))
    net.input_scale.copy_(x.std(0, unbiased=False).clamp_min(.0001))
    net.target_mean.copy_(y.mean())
    net.target_scale.copy_(y.std(unbiased=False).clamp_min(.0001))
    opt = torch.optim.Adam(net.parameters(), lr=.002)
    for step in range(1, 2501):
        i = torch.randint(len(y), (64,), generator=gen, device=x.device)
        loss = ((net(x[i]) - y[i]) / net.target_scale).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 250 == 0:
            assert torch.isfinite(loss)
            print('operator_step', offset + step, float(loss.detach()), flush=True)
    with torch.no_grad():
        stats = {'visible_teaching_mae': float((net(x) - y).abs().mean()), 'examples': len(y)}
        if net.separate:
            stats['opening_stock_slope'] = float(net.carry * net.target_scale / net.input_scale[0])
    return net, stats


def train(data, output):
    digest = hashlib.sha256(data.read_bytes()).hexdigest()
    expected = Path(__file__).with_name('neural-cargo-contrast-inputs.sha256').read_text().strip()
    if digest != expected:
        raise ValueError('The teaching arrays differ from the registered source')
    output.mkdir(parents=True, exist_ok=True)
    metrics = {}
    with np.load(data) as records:
        for seed in range(2):
            for i, arm in enumerate(ARMS):
                source = 'swapped' if arm == 'carry_shuffled' else 'wide'
                x = torch.as_tensor(records[source + '_x'][seed], device='cuda')
                y = torch.as_tensor(records[source + '_y'][seed], device='cuda')
                net, stats = fit(x, y, seed, arm, (seed * len(ARMS) + i) * 2500)
                key = f'{seed}-{arm}'
                metrics[key] = stats
                torch.save(net.cpu().state_dict(), output / (key + '.pt'))
    (output / 'fit.json').write_text(json.dumps({'sha256': digest, 'metrics': metrics}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    train(args.data, args.output)
