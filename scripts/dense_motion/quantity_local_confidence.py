"""Estimate whether a frozen grid cell contains a moving object's center."""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from dense_motion.quantity_query_destination import frozen_features
from dense_motion.quantity_three_lesson import load_bank
from dense_motion.quantity_sweep_student import SweepReader,targets

class LocalConfidence(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers=nn.Sequential(nn.Conv2d(70,32,3,padding=1),nn.GroupNorm(4,32),nn.SiLU(),nn.Conv2d(32,1,1))
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self,features,logits):
        shape=logits.shape
        residual=self.layers(features.flatten(0,1)).reshape(shape[0],2,shape[-2],shape[-1])
        return logits[:,:,1]+residual

def confidence_loss(logits,points,local):
    batch,_,h,w=logits.shape
    cells=(points/8).floor().long()
    ix=cells[...,1].clamp(0,h-1)*w+cells[...,0].clamp(0,w-1)
    hit=torch.zeros((batch,2,h*w),dtype=torch.int32,device=logits.device)
    hit.scatter_add_(2,ix,targets(points)[:,None].expand(-1,2,-1).int())
    pos=hit.reshape(batch*2,h,w)>0
    region=F.max_pool2d(pos.float()[:,None],3,1,1)[:,0].bool()
    x=logits.flatten(0,1);positive=F.softplus(-x).masked_fill(~pos,0).sum()/pos.sum().clamp_min(1)
    # For every near negative taken, replace one far negative. Both objectives
    # retain the same number of background examples even when no block moved.
    scores=F.softplus(x)
    far=scores.masked_fill(region,-torch.inf).flatten(1).topk(24,dim=1).values
    if not local:return positive+far.mean()
    eligible=region&~pos
    near=scores.masked_fill(~eligible,-torch.inf).flatten(1).topk(12,dim=1).values
    count=eligible.flatten(1).sum(1).clamp(max=12)
    nmask=torch.arange(12,device=x.device)[None,:]<count[:,None]
    fmask=torch.arange(24,device=x.device)[None,:]<(24-count)[:,None]
    return positive+(near.masked_fill(~nmask,0).sum()+far.masked_fill(~fmask,0).sum())/(batch*2*24)

def fit(data,out,steps=1500,device='cuda'):
    out.mkdir(exist_ok=True,parents=True)
    old,old_marks,_=load_bank(data/'mixed.npz',device)
    bank,bank_marks,order=load_bank(data/'lessons.npz',device)
    for seed in (0,1):
        reader=SweepReader().to(device).eval()
        reader.load_state_dict(torch.load(data/f'{seed}-extended.pt',map_location=device,weights_only=True))
        for ai,arm in enumerate(('distant','local')):
            torch.manual_seed(95231+seed);rng=np.random.default_rng(95311+seed)
            head=LocalConfidence().to(device)
            opt=torch.optim.AdamW(head.parameters(),lr=.001,weight_decay=.002)
            sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.0001)
            for step in range(steps):
                a=rng.integers(len(old),size=6);b=order['extended'][rng.integers(len(order['extended']),size=6)]
                x=torch.cat([old[a],bank[b]]).float()/127.5-1;p=torch.cat([old_marks[a],bank_marks[b]])
                for axis,dim,size in [(0,-1,320),(1,-2,180)]:
                    if rng.integers(2):x=x.flip((dim,));p[...,axis]=size-1-p[...,axis]
                gain=torch.as_tensor(rng.uniform(.87,1.13,(12,1,3,1,1)),device=device,dtype=x.dtype)
                bias=torch.as_tensor(rng.uniform(-.07,.07,(12,1,3,1,1)),device=device,dtype=x.dtype)
                ft,logits=frozen_features(reader,(x*gain+bias).clamp(-1,1))
                loss=confidence_loss(head(ft,logits),p,arm=='local')
                opt.zero_grad(set_to_none=True);loss.backward();opt.step();sched.step()
                if (step+1)%50==0 or step+1==steps:print('center_step',(2*seed+ai)*steps+step+1,'loss',float(loss.detach()),flush=True)
            torch.save(head.cpu().state_dict(),out/f'{seed}-{arm}.pt')

if __name__=='__main__':
    p=ArgumentParser();p.add_argument('data',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--steps',type=int,default=1500)
    a=p.parse_args();fit(a.data,a.out,a.steps)
