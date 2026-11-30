"""Train matched passive pair readers on contact, lift and permuted-contact labels."""
import argparse
from pathlib import Path
import numpy as np
import torch
from torch import nn
from dense_motion.direction_curriculum_fit import verify
from dense_motion.binding_curves_fit import save

ARMS=('contact','lift','shuffled')


class PassiveReader(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.register_buffer('center',torch.zeros(width))
        self.register_buffer('scale',torch.ones(width))
        self.layers=nn.Sequential(nn.Linear(width,64),nn.SiLU(),nn.Linear(64,1))

    def forward(self,x):
        return self.layers((x-self.center)/self.scale).flatten()


def train(root,out):
    verify(root,'contact-passive-lock.json');out.mkdir(parents=True,exist_ok=True)
    for s in (0,1):
        with np.load(root/f'{s}.npz') as z:
            x=torch.from_numpy(z['x']).cuda();y=torch.from_numpy(z['y']).cuda()
            table=z['table'];count=z['count']
        center=x.mean(0);scale=x.std(0,unbiased=False).clamp_min(.01)
        for j,arm in enumerate(ARMS):
            if (out/f'{s}-{arm}-8000.pt').exists():continue
            torch.manual_seed(509710+s);rng=np.random.default_rng(509711+s)
            model=PassiveReader(x.shape[1]).cuda();model.center.copy_(center);model.scale.copy_(scale)
            opt=torch.optim.AdamW(model.parameters(),lr=.0003)
            for step in range(1,8001):
                layouts=rng.integers(len(count),size=96);idx=table[layouts,rng.integers(count[layouts])]
                loss=nn.functional.binary_cross_entropy_with_logits(model(x[idx]),y[idx,j])
                opt.zero_grad(set_to_none=True);loss.backward();opt.step()
                if step%500==0:
                    assert torch.isfinite(loss)
                    print('contact_passive_step',(3*s+j)*8000+step,s,arm,float(loss.detach()),flush=True)
                if step in (2000,8000):save(out/f'{s}-{arm}-{step}.pt',model.state_dict())


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();train(a.root,a.out)
