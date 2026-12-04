from pathlib import Path
import argparse
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
edges=((0,1),(1,0),(0,4),(4,0))
def block(a,b):
    return nn.Sequential(nn.Conv2d(a,b,3,padding=1),nn.GroupNorm(4,b),nn.SiLU(),nn.Conv2d(b,b,3,padding=1),nn.GroupNorm(4,b),nn.SiLU())
class Net(nn.Module):
    def __init__(self):
        super().__init__();self.stem=nn.Conv2d(3,16,4,stride=2,padding=1);self.low=block(16,16);self.mid=block(16,24);self.deep=block(24,40);self.middle=block(64,24);self.out=block(40,24);self.head=nn.Conv2d(24,6,1)
    def forward(self,x):
        a=self.low(self.stem(x));b=self.mid(F.avg_pool2d(a,2));c=self.deep(F.avg_pool2d(b,2))
        u=self.middle(torch.cat((b,F.interpolate(c,size=b.shape[-2:],mode='bilinear',align_corners=False)),1))
        return self.head(self.out(torch.cat((a,F.interpolate(u,size=a.shape[-2:],mode='bilinear',align_corners=False)),1)))
def centers(im):
    from scipy.ndimage import distance_transform_edt,gaussian_filter
    y=np.zeros(im.shape,np.float32)
    for j in np.unique(im):
        if not j:continue
        m=im==j;dt=distance_transform_edt(np.pad(m,1))[1:-1,1:-1];idx=np.flatnonzero(dt==dt.max());cy,cx=np.argwhere(m).mean(0)
        ys,xs=np.unravel_index(idx,im.shape);ii=np.argmin((ys-cy)**2+(xs-cx)**2);y[ys[ii],xs[ii]]=1
    return (gaussian_filter(y,1.1)*7.60).clip(0,1)
def both(a,dy,dx):
    h,w=a.shape[-2:];return a[...,:h-dy,:w-dx],a[...,dy:,dx:]
def weighted(logit,tgt,weight):
    return (F.binary_cross_entropy_with_logits(logit,tgt,reduction='none')*weight).sum()/weight.sum().clamp_min(1)
def loss(z,seg,heat):
    fg=seg>0;f=fg.float();prob=z[:,0];obj=weighted(prob,f,1+3*f)
    heatloss=weighted(z[:,1],heat,1+30*heat)
    link=obj.new_zeros(())
    for j,(dy,dx) in enumerate(edges):
        a,b=both(seg,dy,dx);logits,_=both(z[:,2+j],dy,dx)
        yes=(a>0)&(b==a);boundary=(a>0)&(b>0)&~yes
        weights=.10+((a>0)|(b>0)).float()+8*boundary.float()
        link+=weighted(logits,yes.float(),weights)
    return obj+heatloss+link/len(edges)
def fit(folder,dest,steps=650,device='cuda'):
    dest.mkdir(exist_ok=True,parents=True)
    with np.load(folder/'fit.npz') as z:rgb=z['rgb'];native=z['teach']
    masks=native[:,1::2,1::2].copy();ct=np.load(folder/'centers.npz')['heat'].astype('float32');del native;assert ct.shape==masks.shape
    for seed in (0,1):
        torch.manual_seed(25080+seed);rng=np.random.default_rng(6850+seed);net=Net().to(device);opt=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.004);sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.0001)
        for step in range(steps):
            ix=rng.integers(len(rgb),size=16)
            x=torch.tensor(rgb[ix],device=device).permute(0,3,1,2).float()/255
            seg=torch.tensor(masks[ix],device=device);y=torch.tensor(ct[ix],device=device)
            # Channel jitter and horizontal flips share geometry across all heads.
            x=(x*(.85+.30*torch.rand((len(ix),3,1,1),device=device))+.035*torch.randn((len(ix),3,1,1),device=device)).clamp(0,1)
            if step%2:x,seg,y=x.flip([-1]),seg.flip([-1]),y.flip([-1])
            err=loss(net(x*2-1),seg,y);opt.zero_grad(set_to_none=True);err.backward();opt.step();sch.step()
            if (step+1)%50==0: print('operator_step',seed*steps+step+1,'loss',round(err.item(),4),flush=True)
        torch.save(net.cpu().state_dict(),dest/f'affinity-{seed}.pt')
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('folder',type=Path);ap.add_argument('dest',type=Path);args=ap.parse_args();fit(args.folder,args.dest)
