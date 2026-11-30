"""Fit matched motion vetoes with and without across-view variation in frozen image features."""
import argparse
from pathlib import Path
import numpy as np
import torch
from torch import nn
from dense_motion.binding_curves_fit import save
from dense_motion.motion_evidence_fit import draws,verify


class GapReader(nn.Module):
    def __init__(self,vary):
        super().__init__()
        self.register_buffer('center',torch.zeros(100))
        self.register_buffer('scale',torch.ones(100))
        self.net=nn.Sequential(nn.Linear(100,64),nn.SiLU(),nn.Linear(64,1))
        self.vary=vary

    def forward(self,x):
        x=(x-self.center)/self.scale
        if not self.vary:x=torch.cat((x[:,:48],torch.zeros_like(x[:,48:96]),x[:,96:]),dim=1)
        return self.net(x).flatten()


def sample(rng,tables,x,replay):
    y=rng.integers(2,size=64);idx=np.zeros(64,int)
    for k,(sizes,table) in enumerate(tables):
        take=y==k;layout=rng.integers(len(sizes),size=take.sum())
        idx[take]=table[layout,rng.integers(sizes[layout])]
    twin,d=rng.integers(2,size=(2,64))
    batch=torch.cat((x[idx,twin,d],replay[rng.integers(len(replay),size=32)]))
    target=torch.as_tensor(np.r_[y*twin,np.zeros(32)],dtype=torch.float32,device=x.device)
    return batch,target


def train(root,out):
    verify(root,'gap-variation-lock.json');out.mkdir(exist_ok=True,parents=True)
    for s in (0,1):
        with np.load(root/f'{s}.npz') as a:
            table=draws(a['ids'],a['y'])
            x=torch.from_numpy(a['x']).cuda();replay=torch.from_numpy(a['replay']).cuda()
        allx=torch.cat((x.reshape(-1,100),replay))
        center=allx.mean(0);scale=allx.std(0,unbiased=False).clamp_min(.01)
        for j,name in enumerate(('mean','variation')):
            if (out/f'{s}-{name}-8000.pt').exists():continue
            torch.manual_seed(500191+s);rng=np.random.default_rng(500921+s)
            net=GapReader(bool(j)).cuda();net.center.copy_(center);net.scale.copy_(scale)
            opt=torch.optim.AdamW(net.parameters(),lr=.0003)
            for step in range(1,8001):
                batch,target=sample(rng,table,x,replay)
                loss=nn.functional.binary_cross_entropy_with_logits(net(batch),target)
                opt.zero_grad(set_to_none=True);loss.backward();opt.step()
                if step%500==0:
                    assert torch.isfinite(loss)
                    print('gap_step',(2*s+j)*8000+step,s,name,float(loss.detach()),flush=True)
                if step in (2000,8000):save(out/f'{s}-{name}-{step}.pt',net.state_dict())


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();train(a.root,a.out)
