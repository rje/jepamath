"""Train one local detection per real arrival with persistence across neighboring images."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class VoteReader(nn.Module):
    def __init__(self):
        super().__init__()
        self.map=nn.Sequential(nn.Conv2d(6,24,5,2,2),nn.SiLU(),nn.Conv2d(24,32,3,2,1),nn.SiLU(),
                               nn.Conv2d(32,48,3,padding=1),nn.SiLU(),nn.Conv2d(48,48,3,padding=2,dilation=2),
                               nn.SiLU(),nn.Conv2d(48,32,3,padding=1),nn.SiLU(),nn.Conv2d(32,1,1))
        nn.init.constant_(self.map[-1].bias,-3.)

    def forward(self,frame,empty):
        return self.map(torch.cat((frame,frame-empty),1))[:,0]


def peaks(scores):
    # A 3x3 maximum; greedily break plateaus in row-major order. Neighboring equal
    # maxima that touch share one vote. Different separated peaks remain distinct.
    from scipy.ndimage import maximum_filter,label
    candidate=(scores>=0)&(scores==maximum_filter(scores,size=3,mode='constant',cval=-np.inf))
    labels,n=label(candidate,np.ones((3,3)))
    return [np.argwhere(labels==i)[0].tolist() for i in range(1,n+1)]


def objective(net,before,after,empty,point,rect):
    b,a,e=net(torch.cat((before,after,empty)),empty.repeat(3,1,1,1)).chunk(3)
    batch=torch.arange(len(b),device=b.device)
    y,x=point.T
    positive=F.softplus(-a[batch,y,x]).mean()
    previous=F.softplus(b[batch,y,x]).mean()
    gy=torch.arange(24,device=b.device)[None,:,None]
    gx=torch.arange(32,device=b.device)[None,None,:]
    inside=(gy*4>=rect[:,0,None,None])&(gy*4<rect[:,1,None,None])&(gx*4>=rect[:,2,None,None])&(gx*4<rect[:,3,None,None])
    chosen=(gy==y[:,None,None])&(gx==x[:,None,None])
    # Keep any pre-existing response in the box; other cells should not gain a vote.
    increase=(a.sigmoid()-b.detach().sigmoid()).relu().masked_fill(chosen|~inside,0)
    compact=increase.amax((1,2)).mean()
    outside=(a.sigmoid()-b.sigmoid()).abs().masked_fill(inside,0).flatten(1)
    persist=outside.topk(8,dim=1).values.mean()
    blank=F.softplus(e.flatten(1).topk(8,dim=1).values).mean()
    return positive+previous+2*compact+2*persist+blank


def fit(folder,out,device='cuda',updates=2000):
    t=json.loads(Path(__file__).with_name('real-vote-targets.json').read_text())
    path=folder/'real-localized.npz';assert hashlib.sha256(path.read_bytes()).hexdigest()==t['rgb_sha256']
    with np.load(path) as f:
        images=torch.as_tensor(f['scenes'],device=device).permute(0,1,2,5,3,4).float()/255
    pt=torch.tensor(t['points'],device=device);rect=torch.tensor(t['rectangles'],device=device)
    out.mkdir(parents=True,exist_ok=True);records=[]
    for seed in (0,1):
        for arm,name in enumerate(t['order']):
            torch.manual_seed(9020+seed);rng=np.random.default_rng(9120+seed)
            net=VoteReader().to(device);opt=torch.optim.AdamW(net.parameters(),lr=.00065,weight_decay=.0001);log=[]
            for step in range(1,updates+1):
                g=rng.integers(19,size=12);v=rng.integers(2,size=12);i=rng.integers(10,size=12)
                gain=float(rng.uniform(.9,1.1))
                before,after,empty=[(images[g,v,k]*gain).clamp(0,1) for k in (i,i+1,0)]
                loss=objective(net,before,after,empty,pt[g,v,i,arm],rect[g,v,i,arm])
                opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(net.parameters(),10);opt.step()
                if step%250==0 or step==updates:
                    value=float(loss.detach());assert np.isfinite(value);log.append([step,value])
                    print('operator_step',(2*seed+arm)*updates+step,value,flush=True)
            torch.save(net.cpu().state_dict(),out/f'{seed}-{name}.pt')
            records.append(dict(seed=seed,arm=name,loss=log))
    (out/'fit.json').write_text(json.dumps(records,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('data',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    fit(a.data,a.out)
