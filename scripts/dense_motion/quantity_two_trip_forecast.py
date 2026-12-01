"""Predict the revealed box histogram from the whole masked pre-reveal RGB history."""
import argparse
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class VisualForecast(nn.Module):
    def __init__(self):
        super().__init__()
        self.motion=nn.Sequential(nn.Conv1d(128,64,3,padding=1),nn.GELU(),
                                  nn.Conv1d(64,48,5,padding=2),nn.GELU())
        self.head=nn.Sequential(nn.Linear(48*2+64,128),nn.GELU(),nn.Linear(128,64))

    def forward(self, sequence, initial):
        features=self.motion(torch.asinh(sequence.transpose(1,2)/12))
        scene=torch.log1p(initial/32)
        return self.head(torch.cat([features.mean(-1),features.amax(-1),scene],-1))


def fit(data,out,seed,shuffle):
    torch.manual_seed(5213+seed)
    x,target,initial=data
    model=VisualForecast().cuda()
    optim=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.002)
    rng=torch.Generator(device='cuda').manual_seed(35931+seed)
    losses=[]
    for t in range(3000):
        ids=torch.randint(len(x),(24,),generator=rng,device='cuda')
        truth=target[ids]
        flip=torch.rand((len(ids),1,2,1),device='cuda',generator=rng)<.5
        if shuffle:
            z=truth.reshape(-1,2,2,64)
            truth=torch.where(flip,z.flip(1),z).reshape_as(truth)
        pred=model(x[ids].flatten(0,1),initial[ids].repeat_interleave(4,0)).reshape_as(truth)
        # Predict the absolute appearance and preserve differences between
        # possible histories within each layout with equal per-layout weight.
        relative=truth-truth.mean(1,keepdim=True)
        scale=relative.abs().sum(-1).mean(1).clamp_min(.4)
        loss=F.smooth_l1_loss(pred,truth,beta=.15)
        residual=(pred-pred.mean(1,keepdim=True))-relative
        loss=loss+(residual.abs().sum(-1).mean(1)/scale).mean()*.04
        optim.zero_grad();loss.backward();optim.step()
        if t==2199:
            for group in optim.param_groups:group['lr']=.0003
        if (t+1)%500==0:
            losses.append(float(loss))
            print('operator_step',seed*6000+int(shuffle)*3000+t+1,flush=True)
    name=('shuffled' if shuffle else 'aligned')+str(seed)
    torch.save(dict(weights=model.state_dict(),losses=losses),out/(name+'.pt'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('data',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();d=np.load(a.data/'fit.npz')
    data=tuple(torch.tensor(d[k],device='cuda',dtype=torch.float32) for k in ('x','target','initial'))
    x,target,initial=data;assert len(x)==1024 and x.shape[1:]==(4,51,128)
    a.out.mkdir(exist_ok=True,parents=True)
    for seed in (0,1):
        for sh in (False,True):fit((x,target/32,initial),a.out,seed,sh)
