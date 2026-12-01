"""A snapshot stock reader trained with physical insertion paths and cross-view agreement."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn


class StockReader(nn.Module):
    def __init__(self):
        super().__init__()
        self.map=nn.Sequential(nn.Conv2d(6,16,5,stride=2,padding=2),nn.SiLU(),
                               nn.Conv2d(16,24,3,stride=2,padding=1),nn.SiLU(),
                               nn.Conv2d(24,32,3,stride=2,padding=1),nn.SiLU(),
                               nn.Conv2d(32,32,3,padding=2,dilation=2),nn.SiLU(),
                               nn.Conv2d(32,1,1))

    def forward(self,frame,empty):
        channels=torch.cat((frame,frame-empty),dim=1)
        return self.map(channels).sum((1,2,3))/12


def permutations(n):
    rng=np.random.default_rng(41018);order=[]
    for _ in range(n):
        p=rng.permutation(10)
        while (p==np.arange(10)).any():p=rng.permutation(10)
        order.append(np.r_[0,p+1])
    return np.array(order)


def fit(folder,out):
    path=folder/'teaching.npz'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==Path(__file__).with_name('scene-stock-source.sha256').read_text().strip()
    with np.load(path) as f:scenes=torch.as_tensor(f['scenes'],device='cuda').permute(0,1,2,5,3,4).float()/255
    assert scenes.shape==(7,2,11,3,96,128)
    out.mkdir(exist_ok=True,parents=True)
    first,last=torch.triu_indices(11,11,offset=2,device='cuda')
    shuffled=torch.as_tensor(permutations(len(scenes)),device='cuda')
    fits=[]
    for seed in (0,1):
        for a,arm in enumerate(('aligned','shuffled')):
            torch.manual_seed(7310+seed)
            net=StockReader().cuda()
            opt=torch.optim.AdamW(net.parameters(),lr=.0005,weight_decay=.0001)
            rng=np.random.default_rng(8310+seed)
            losses=[]
            for step in range(1,1501):
                g=int(rng.integers(len(scenes)));frames=scenes[g]
                if a:frames=frames[:,shuffled[g]]
                if rng.integers(2):frames=frames.flip([-1])
                frames=(frames*float(rng.uniform(.9,1.1))).clamp(0,1)
                empty=frames[:,:1].expand_as(frames)
                value=net(frames.flatten(0,1),empty.reshape(-1,3,96,128)).reshape(2,11)
                stock=value-value[:,:1]
                change=(stock.diff()-1).square().mean()
                path_loss=((stock[:,last]-stock[:,first])-(last-first)).square().mean()
                agreement=(stock[0]-stock[1]).square().mean()
                loss=change+.25*(path_loss+agreement)
                opt.zero_grad(set_to_none=True);loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),10);opt.step()
                if step%250==0:
                    assert torch.isfinite(loss)
                    losses.append([step,float(change.detach()),float(path_loss.detach()),float(agreement.detach())])
                    print('operator_step',(seed*2+a)*1500+step,losses[-1][1:],flush=True)
            torch.save(net.cpu().state_dict(),out/f'{seed}-{arm}.pt')
            fits.append(dict(arm=arm,seed=seed,progress=losses))
    (out/'fit.json').write_text(json.dumps(fits,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('data',type=Path);p.add_argument('--out',required=True,type=Path)
    a=p.parse_args();fit(a.data,a.out)
