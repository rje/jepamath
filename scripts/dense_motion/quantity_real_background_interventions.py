"""Learn object centers in paired inventories with and without photographic surroundings."""
import argparse
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from dense_motion.quantity_real_persistent_objects import Presence,SweepReader,features,load,dense_loss

def loss_for_centers(output,points):
    valid=points[...,0]>=0
    batch,_=valid.nonzero(as_tuple=True)
    xy=points[valid]/4
    ij=xy.floor().long()
    x,y=ij.unbind(1)
    positive=torch.zeros_like(output[:,0],dtype=torch.bool)
    positive[batch,y,x]=True
    loss=dense_loss(output[:,0],positive)
    if len(batch):
        predicted=output[batch,1:,y,x].sigmoid()
        loss=loss+.5*F.smooth_l1_loss(predicted,xy-ij,beta=.15)
    return loss

def fit(folder,dest,steps=600,device='cuda'):
    data=load(folder,'fit.npz');replay=load(folder,'training.npz');dest.mkdir(exist_ok=True,parents=True)
    for seed in (0,1):
        body=SweepReader().to(device).eval()
        body.load_state_dict(torch.load(folder/f'{seed}-edge.pt',map_location='cpu',weights_only=True))
        body.requires_grad_(False)
        for ai,arm in enumerate(('photo','wood')):
            rng=np.random.default_rng(77311+seed);torch.manual_seed(50773+seed)
            head=Presence(body).to(device)
            head.load_state_dict(torch.load(folder/f'{seed}-presence.pt',map_location='cpu',weights_only=True))
            opt=torch.optim.AdamW(head.parameters(),lr=.0006,weight_decay=.003)
            sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00008)
            for step in range(steps):
                idx=rng.integers(len(data['marks']),size=12);t=rng.integers(2,size=12)
                sim=rng.integers(len(replay['rgb']),size=4);u=rng.integers(2,size=4)
                rgb=np.concatenate([data[arm][idx,t],replay['rgb'][sim,4*u]])
                pts=np.concatenate([data['marks'][idx,t],replay['marks'][sim,u]/2])
                valid=pts[...,0]>=0
                for axis,size,dim in [(0,160,2),(1,90,1)]:
                    if rng.integers(2):
                        rgb=np.flip(rgb,dim)
                        v=pts[...,axis]
                        v[valid]=np.clip(size-1-v[valid],0,size-1)
                image=torch.as_tensor(np.ascontiguousarray(rgb),device=device)
                truth=torch.as_tensor(pts,device=device)
                out=head(features(body,image))
                loss=loss_for_centers(out,truth)
                opt.zero_grad(set_to_none=True);loss.backward();opt.step();sched.step()
                if (step+1)%50==0:print('operator_step',(2*seed+ai)*steps+step+1,'loss',float(loss.detach()),flush=True)
            torch.save(head.cpu().state_dict(),dest/f'{seed}-{arm}.pt')
if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('folder',type=Path);cli.add_argument('dest',type=Path);args=cli.parse_args();fit(args.folder,args.dest)
