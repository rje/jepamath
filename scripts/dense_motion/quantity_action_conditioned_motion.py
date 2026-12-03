"""Supervise movement at the same opening location under alternative robot actions."""
from pathlib import Path
import argparse
import numpy as np
import torch
from torch.nn import functional as F
from dense_motion.quantity_camera_motion_anchors import SweepReader,camera_loss
from dense_motion.quantity_cross_paint_motion import objective
def branch_loss(output,points,alternatives):
    if not alternatives.numel():return output.sum()*0
    source,object_index,other=alternatives.unbind(1)
    x,y=(points[source,0,object_index]/8).floor().long().unbind(1)
    return F.softplus(1-output[source,0,1,y,x]+output[other,0,1,y,x]).mean()
def fit(folder,dest,steps=300):
    dest.mkdir(parents=True,exist_ok=True)
    def tensors(name,keys):
        with np.load(folder/name) as z:return [torch.from_numpy(z[k]).cuda() for k in keys]
    sim,points=tensors('fit.npz',['rgb','points'])
    with np.load(folder/'fit.npz') as z:counts=z['count']
    camera,marks=tensors('camera.npz',['rgb','targets'])
    with np.load(folder/'camera.npz') as z:kinds=z['kind'];sources=z['source']
    branch,locations,valid_branch,negatives=tensors('branches.npz',['rgb','points','valid','alternatives'])
    with np.load(folder/'branches.npz') as z:n_alt=z['n_alt']
    groups=[[np.flatnonzero((sources==h)&(kinds==kind)) for h in np.unique(sources[kinds==kind])] for kind in (True,False)]
    bins=[np.flatnonzero(counts==i) for i in range(3)]
    for seed in (0,1):
        for ai,arm in enumerate(('contrast','control')):
            model=SweepReader().cuda();model.load_state_dict(torch.load(folder/f'{seed}-camera.pt',weights_only=True,map_location='cpu'))
            rng=np.random.default_rng(seed+60023);torch.manual_seed(seed+611)
            opt=torch.optim.AdamW(model.parameters(),lr=.00012,weight_decay=.002)
            sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00002)
            for t in range(steps):
                idx=np.concatenate([rng.choice(group,2,replace=True) for group in bins])
                ci=[rng.choice(group[i]) for group,k in zip(groups,(4,2)) for i in rng.integers(len(group),size=k)]
                lay=int(rng.integers(len(n_alt)));paint=int(rng.integers(2))
                rgb=torch.cat([sim[idx,rng.integers(4,size=len(idx))],camera[ci],branch[lay,:,paint]]).permute(0,1,4,2,3).float()/127.5-1
                a=points[idx].clone();b=marks[ci].clone();c=locations[lay].clone()
                valid=torch.arange(a.shape[2],device='cuda')[None,:]<torch.as_tensor(counts[idx],device='cuda')[:,None]
                for axis,dim,size in ((0,-1,320),(1,-2,180)):
                    if rng.integers(2):
                        rgb=rgb.flip((dim,));a[...,axis]=size-1-a[...,axis];b[...,axis]=size-1-b[...,axis];c[...,axis]=size-1-c[...,axis]
                out=model(rgb);contrast=branch_loss(out[12:],c,negatives[lay,:n_alt[lay]])
                loss=objective(out[:6],a,valid)+.6*camera_loss(out[6:12],b,4)+.7*objective(out[12:],c,valid_branch[lay])+(.5 if arm=='contrast' else 0)*contrast
                opt.zero_grad(set_to_none=True);loss.backward();opt.step();sched.step()
                if (t+1)%50==0:print('operator_step',(seed*2+ai)*steps+t+1,'loss',float(loss.detach()),flush=True)
            torch.save(model.cpu().state_dict(),dest/f'{seed}-{arm}.pt')
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('folder',type=Path);parser.add_argument('dest',type=Path);args=parser.parse_args();fit(args.folder,args.dest)
