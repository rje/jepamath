"""Fit a two-exposure movement veto from paired demonstrations."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn


def fit(features,mode,seed):
    torch.manual_seed(seed)
    count=len(features)
    x=features[:,:2] if mode!='final' else np.repeat(features[:,2:],2,axis=1)
    y=np.broadcast_to([0.,1.],(count,2)).copy()
    if mode=='shuffled':
        swap=np.random.default_rng(3113+seed).random(count)<.5
        y[swap]=1-y[swap]
    x=torch.tensor(x.reshape(count*2,-1),device='cuda')
    mean=x.mean(0);scale=x.std(0).clamp_min(.1);x=(x-mean)/scale
    y=torch.tensor(y.ravel(),dtype=torch.float32,device='cuda')
    net=nn.Sequential(nn.Linear(x.shape[1],16),nn.Tanh(),nn.Linear(16,1)).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.006,weight_decay=.01)
    for _ in range(400):
        loss=nn.functional.binary_cross_entropy_with_logits(net(x)[:,0],y)
        opt.zero_grad();loss.backward();opt.step()
    correct=(net(x)[:,0]>0).eq(y.bool()).reshape(count,2)
    array=lambda t:t.detach().cpu().tolist()
    return dict(mean=array(mean),scale=array(scale),weights=[array(p) for p in net.parameters()],
                correct=int(correct.sum()),both=int(correct.all(1).sum()),pairs=count)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('data',type=Path);p.add_argument('out',type=Path)
    args=p.parse_args();data=np.load(args.data/'source.npz')['x'];result={}
    for seed in (0,1):
        for mode in ('aligned','shuffled','final'):
            result[f'{mode}{seed}']=fit(data,mode,seed)
            print('operator_step',len(result),flush=True)
    args.out.mkdir(parents=True,exist_ok=True)
    (args.out/'readers.json').write_text(json.dumps(result)+'\n')
