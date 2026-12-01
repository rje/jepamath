"""Train a time-summed cargo readout with matched outcomes across object sizes."""
import argparse
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class DeliveryForecast(nn.Module):
    def __init__(self):
        super().__init__()
        self.motion=nn.Sequential(nn.Conv1d(128,64,3,padding=1),nn.GELU(),
                                  nn.Conv1d(64,48,5,padding=2),nn.Tanh())
        self.head=nn.Sequential(nn.Linear(112,128),nn.GELU(),nn.Linear(128,64))

    def forward(self,x,initial):
        motion=self.motion(torch.asinh(x.transpose(1,2)/12)).sum(-1)
        return self.head(torch.cat((motion,torch.log1p(initial/32)),-1))


def fit(data,out,seed,arm):
    x,target,initial=data
    torch.manual_seed(5213+seed)
    model=DeliveryForecast().cuda()
    optim=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.002)
    rng=torch.Generator(device='cuda').manual_seed(35931+seed)
    losses=[]
    for step in range(3000):
        layouts=torch.randint(len(x),(24,),generator=rng,device='cuda')
        sizes=torch.randint(3,(24,),generator=rng,device='cuda')
        flip=torch.rand((len(layouts),1,2,1),generator=rng,device='cuda')<.5
        truth=target[layouts,sizes] if arm=='direct' else target[layouts,1]
        if arm=='shuffled':
            pairs=truth.reshape(-1,2,2,64)
            truth=torch.where(flip,pairs.flip(1),pairs).reshape_as(truth)
        pred=model(x[layouts,sizes].flatten(0,1),initial[layouts].repeat_interleave(4,0)).reshape_as(truth)
        relative=truth-truth.mean(1,keepdim=True)
        scale=relative.abs().sum(-1).mean(1).clamp_min(.4)
        residual=pred-pred.mean(1,keepdim=True)-relative
        loss=F.smooth_l1_loss(pred,truth,beta=.15)+.04*(residual.abs().sum(-1).mean(1)/scale).mean()
        optim.zero_grad();loss.backward();optim.step()
        if step==2199:
            for group in optim.param_groups:group['lr']=.0003
        if (step+1)%500==0:
            losses.append(float(loss))
            print('operator_step',seed*9000+('structured','direct','shuffled').index(arm)*3000+step+1,flush=True)
    path=out/f'{arm}{seed}.pt'
    temp=path.with_suffix('.tmp')
    torch.save(dict(weights=model.state_dict(),losses=losses),temp)
    temp.replace(path)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('data',type=Path);p.add_argument('out',type=Path)
    args=p.parse_args();source=np.load(args.data/'train.npz')
    data=tuple(torch.as_tensor(source[k],device='cuda',dtype=torch.float32) for k in ('x','target','initial'))
    x,target,initial=data
    assert x.shape==(128,3,4,51,128) and target.shape==(128,3,4,64) and initial.shape==(128,64)
    args.out.mkdir(parents=True,exist_ok=True)
    for seed in (0,1):
        for arm in ('structured','direct','shuffled'):
            path=args.out/f'{arm}{seed}.pt'
            if path.exists():
                saved=torch.load(path,weights_only=True,map_location='cpu')
                DeliveryForecast().load_state_dict(saved['weights'])
                if len(saved['losses'])!=6 or not np.isfinite(saved['losses']).all():
                    raise ValueError(f'Incomplete recovered fit: {path}')
                print('Restored completed fit',path.name,flush=True)
                continue
            fit((x,target/32,initial),args.out,seed,arm)
