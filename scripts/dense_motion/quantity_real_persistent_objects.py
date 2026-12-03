"""Localize both moved and stationary objects from video-derived occupied/empty sites."""
import argparse
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from dense_motion.quantity_sweep_student import SweepReader,dense_loss
from dense_motion.quantity_boundary_event_head import represent

class Presence(nn.Module):
    def __init__(self,body):
        super().__init__()
        self.base=nn.Conv2d(48,3,1)
        self.residual=nn.Sequential(nn.Conv2d(48,32,3,padding=1),nn.GroupNorm(4,32),nn.SiLU(),nn.Conv2d(32,3,1))
        with torch.no_grad():
            self.base.weight.copy_(body.readout.weight[[0,2,3]])
            self.base.bias.copy_(body.readout.bias[[0,2,3]])
            nn.init.zeros_(self.residual[-1].weight);nn.init.zeros_(self.residual[-1].bias)
    def forward(self,x):return self.base(x)+self.residual(x)

def cells(out,pts):
    ij=(pts/8).floor().long()
    index=ij[...,1].clamp(0,out.size(-2)-1)*out.size(-1)+ij[...,0].clamp(0,out.size(-1)-1)
    values=out.flatten(2).gather(2,index[:,None].expand(-1,3,-1)).transpose(1,2)
    return values,pts/8-ij,index

def occupied_loss(values,offsets):
    return F.softplus(-values[...,0]).mean()+.5*F.smooth_l1_loss(values[...,1:].sigmoid(),offsets,beta=.15)

def load(folder,name):
    with np.load(folder/name) as z:return {k:z[k] for k in z.files}

def balanced(rng,shards,n):
    return np.array([rng.choice(np.flatnonzero(shards==s)) for s in rng.choice(np.unique(shards),n)])

def features(body,rgb):
    movie=rgb.permute(0,3,1,2).float()/127.5-1
    return represent(body,movie[:,None].expand(-1,5,-1,-1,-1))

def fit(folder,dest,steps=300,device='cuda'):
    sim=load(folder,'training.npz');real=load(folder,'fit.npz');tool=load(folder,'tools.npz')
    dest.mkdir(exist_ok=True,parents=True)
    for seed in (0,1):
        body=SweepReader().to(device).eval()
        body.load_state_dict(torch.load(folder/f'{seed}-edge.pt',map_location='cpu',weights_only=True))
        for ai,arm in enumerate(('presence','control')):
            torch.manual_seed(3901+seed);rng=np.random.default_rng(21794+seed)
            head=Presence(body).to(device);opt=torch.optim.AdamW(head.parameters(),lr=.00065,weight_decay=.003)
            decay=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00008)
            for step in range(steps):
                ids=rng.integers(len(sim['rgb']),size=6);t=rng.integers(2,size=6)
                rid=balanced(rng,real['shards'],6);tid=balanced(rng,tool['shards'],4);nm=len(rid)*2
                rgb=np.concatenate([sim['rgb'][ids,t*4],real['rgb'][rid].reshape(nm,90,160,3),tool['rgb'][tid]])
                sm=sim['marks'][ids,t].copy();rp=real['marks'][rid].copy();tp=tool['marks'][tid].copy()
                for axis,size,dim in ((0,320,2),(1,180,1)):
                    if rng.integers(2):
                        rgb=np.flip(rgb,axis=dim)
                        for m in (sm,rp,tp):m[...,axis]=size-1-m[...,axis]
                def tensor(arr):return torch.as_tensor(np.ascontiguousarray(arr),device=device)
                out=head(features(body,tensor(rgb)));sv,so,ix=cells(out[:6],tensor(sm))
                mask=torch.zeros_like(out[:6,0]).flatten(1).scatter_(1,ix,1).view_as(out[:6,0]).bool()
                loss=dense_loss(out[:6,0],mask)+.5*F.smooth_l1_loss(sv[...,1:].sigmoid(),so,beta=.15)
                realout=out[6:6+nm]
                def at(q):return cells(realout,tensor(q.reshape(nm,1,2)))[:2]
                stat=at(np.repeat(rp[:,2:3],2,axis=1));neg,_,_=cells(out[-4:],tensor(tp[:,None]))
                loss=loss+.6*occupied_loss(*stat)+.6*F.softplus(neg[...,0]).mean()
                if arm=='presence':
                    mv=at(rp[:,:2]);other,_=at(rp[:,1::-1]);bare=tensor(real['bare'][rid].reshape(-1))
                    loss=loss+.8*(occupied_loss(*mv)+F.softplus(other[bare,:,0]).mean())
                opt.zero_grad(set_to_none=True);loss.backward();opt.step();decay.step()
                if (step+1)%50==0:print('operator_step',(2*seed+ai)*steps+step+1,'loss',float(loss.detach()),flush=True)
            torch.save(head.cpu().state_dict(),dest/f'{seed}-{arm}.pt')

if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('folder',type=Path);cli.add_argument('dest',type=Path);args=cli.parse_args();fit(args.folder,args.dest)
