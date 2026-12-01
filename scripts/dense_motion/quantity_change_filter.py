"""Learn a shared region gate from weak zero/one bag labels and save portable weights."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def fit(data, seed, shuffled, device):
    torch.manual_seed(seed)
    x=torch.tensor(data['x'],device=device)
    mask=torch.tensor(data['mask'],device=device)
    labels=data['y'].copy()
    if shuffled:
        rng=np.random.default_rng(3701+seed)
        for scene in np.unique(data['scene']):
            indices=np.flatnonzero(data['scene']==scene)
            labels[indices]=rng.permutation(labels[indices])
    y=torch.tensor(labels,device=device)
    mean=x[mask].mean(0)
    scale=x[mask].std(0).clamp_min(.05)
    x=(x-mean)/scale
    model=nn.Sequential(nn.Linear(x.shape[-1],16),nn.Tanh(),nn.Linear(16,1)).to(device)
    optim=torch.optim.AdamW(model.parameters(),lr=.008,weight_decay=.01)
    for iteration in range(300):
        logits=model(x).squeeze(-1).clamp(-12,12)
        log_zero=(F.logsigmoid(-logits)*mask).sum(-1)
        log_one=log_zero+logits.masked_fill(~mask,-1000).logsumexp(-1)
        positive=(y==1)&mask.any(1)
        loss=-.5*(log_zero[y==0].mean()+log_one[positive].mean())
        optim.zero_grad();loss.backward();optim.step()
    with torch.no_grad():
        count=((model(x).squeeze(-1)>0)&mask).sum(1)
    param=lambda v:v.detach().cpu().tolist()
    return dict(mean=param(mean),scale=param(scale),weights=[param(p) for p in model.parameters()],
                zero_correct=int(((count==0)&(y==0)).sum()),one_correct=int(((count==1)&(y==1)).sum()),
                zero=int((y==0).sum()),one=int((y==1).sum()),positive_with_candidate=int(positive.sum()))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('data',type=Path);p.add_argument('out',type=Path)
    args=p.parse_args()
    result={}
    with np.load(args.data/'bags.npz') as data:
        for seed in (0,1):
            for shuffled in (False,True):
                key=('shuffled' if shuffled else 'aligned')+str(seed)
                result[key]=fit(data,seed,shuffled,'cuda')
                print('operator_step',len(result),flush=True)
    args.out.mkdir(exist_ok=True,parents=True)
    (args.out/'filters.json').write_text(json.dumps(result)+'\n')
