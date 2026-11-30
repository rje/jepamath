"""Predict the eventual uncovered visual readout using only causal glimpse features."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

ARMS = ('joint', 'scalar', 'distance')
STOCKS = np.array(list(itertools.product((0, 1), repeat=3)))


class Predictor(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        if arm == 'distance':
            self.gate = nn.Linear(1, 1)
            self.calibration = nn.Linear(1, 1)
            nn.init.zeros_(self.gate.weight)
            nn.init.zeros_(self.gate.bias)
            nn.init.ones_(self.calibration.weight)
            nn.init.zeros_(self.calibration.bias)
        else:
            self.memory = nn.GRU(3, 48, batch_first=True)
            self.head = nn.Linear(48, 1)

    def forward(self, x):
        xy = x[:, :, 1:] - x[:, :1, 1:]
        if self.arm == 'distance':
            dist = torch.cdist(xy, xy)
            unseen = torch.ones_like(dist[0], dtype=torch.bool).triu()
            nearest = dist.masked_fill(unseen, float('inf')).amin(-1, keepdim=True)
            # The first observation always contributes. Later weights depend only on past coordinates.
            first = nearest.isinf()
            weights = self.gate(nearest.masked_fill(first, 0)).sigmoid().masked_fill(first, 1)
            return self.calibration((x[:, :, :1] * weights).sum(1)).squeeze(-1)
        if self.arm == 'scalar':
            xy = torch.zeros_like(xy)
        _, h = self.memory(torch.cat((x[:, :, :1], xy), -1))
        return self.head(h[0]).squeeze(-1)


def read_inputs(root, seed):
    data = {}
    for c in range(4):
        with np.load(root / f'{c}.npz') as z:
            for k in ('xy', f'visible{seed}', f'future{seed}', 'ids'):
                data.setdefault(k, []).append(z[k])
    data = {k: np.concatenate(cols) for k,cols in data.items()}
    return np.concatenate([data[f'visible{seed}'][:,:,None], data['xy']], -1), data[f'future{seed}'], data['ids']


def run(root, out):
    out.mkdir(exist_ok=True, parents=True)
    lock = json.loads(Path(__file__).with_name('glimpse-lock.json').read_text())
    assert all(hashlib.sha256((root/k).read_bytes()).hexdigest()==sha for k,sha in lock.items())
    for s in (0,1):
        inp, targets, ids = read_inputs(root,s)
        assert len(set(ids))==96 and np.all((ids>=386000000)&(ids<387000000))
        xx, yy = [torch.tensor(x,device='cuda',dtype=torch.float32) for x in (inp,targets)]
        for arm_num,arm in enumerate(ARMS):
            torch.manual_seed(608+s)
            rng=np.random.default_rng(609+s)
            model=Predictor(arm).cuda()
            opt=torch.optim.Adam(model.parameters(),lr=.005 if arm=='distance' else .002)
            for step in range(1,3001):
                length = int(rng.integers(3,8))
                batch=192
                layout=rng.integers(len(inp),size=batch)
                stock=rng.integers(8,size=batch)
                loc=np.tile(np.arange(3),(batch,1))
                loc=np.concatenate([loc,rng.integers(3,size=(batch,length-3))],axis=1)
                loc=np.take_along_axis(loc,np.argsort(rng.random(loc.shape),axis=1),axis=1)
                indices=2*loc+STOCKS[stock[:,None],loc]
                x=xx[layout[:,None],indices]
                y=yy[layout,stock]
                out_y=model(x)
                loss=nn.functional.smooth_l1_loss(out_y,y,beta=.5)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),2.)
                opt.step()
                if step in (1000,3000):
                    torch.save(model.cpu().state_dict(),out/f'{s}-{arm}-{step}.pt')
                    model.cuda()
                if step%500==0:
                    print('memory_step',s*9000+arm_num*3000+step,arm,float(loss.detach()),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    run(a.root,a.out)
