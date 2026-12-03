"""Continue the RGB motion reader with sparse evidence from real camera recordings."""
from pathlib import Path
import argparse
import numpy as np
import torch
from torch.nn import functional as F
from dense_motion.quantity_sweep_student import SweepReader
from dense_motion.quantity_cross_paint_motion import objective

def at_cells(maps,points):
    _,_,channels,height,width=maps.shape
    coords=points/8;cells=coords.floor().long()
    idx=cells[...,1].clamp(0,height-1)*width+cells[...,0].clamp(0,width-1)
    v=maps.flatten(-2).gather(-1,idx[:,:,None,None].expand(-1,-1,channels,1)).squeeze(-1)
    return v,coords-cells

def camera_loss(output,marks,npartner):
    pos=marks[:npartner,:2]
    target,offset=at_cells(output[:npartner],pos)
    fixed=marks[:npartner,2:3].expand(-1,2,-1)
    stay,_=at_cells(output[:npartner],fixed)
    tm=marks[npartner:,0:1].expand(-1,2,-1)
    tool,_=at_cells(output[npartner:],tm)
    valid=torch.linalg.vector_norm(fixed-pos,dim=-1)>12
    neg=torch.cat([stay[...,1][valid],tool[:,0,1]])
    loss=F.softplus(-target[...,1]).mean()+F.softplus(neg).mean()
    loss=loss+.5*F.smooth_l1_loss(target[...,2:4].sigmoid(),offset,beta=.15)
    loss=loss+2*F.smooth_l1_loss(target[...,4:6],(pos.flip((1,))-pos)/160,beta=.05)
    target_desc=F.normalize(target[...,6:],dim=-1);fixed_desc=F.normalize(stay[...,6:],dim=-1)
    same=(target_desc*target_desc.flip((1,))).sum(-1)
    other=(target_desc*fixed_desc.flip((1,))).sum(-1)
    clear=valid.all(1)[:,None]
    contrast=(F.softplus(8*(other-same))*clear).sum()/(2*clear.sum()).clamp_min(1)
    return loss+.35*contrast

def fit(directory,dest,steps=300):
    dest.mkdir(parents=True,exist_ok=True)
    with np.load(directory/'fit.npz') as z:
        sim=torch.from_numpy(z['rgb']).cuda();points=torch.from_numpy(z['points']).cuda();counts=z['count']
    with np.load(directory/'camera.npz') as z:
        camera=torch.from_numpy(z['rgb']).cuda();marks=torch.from_numpy(z['targets']).cuda();kinds=z['kind'];sources=z['source']
    bins=[np.flatnonzero(counts==n) for n in range(3)]
    groups=[[np.flatnonzero((sources==h)&(kinds==kind)) for h in np.unique(sources[kinds==kind])] for kind in (True,False)]
    for s in (0,1):
        for ai,arm in enumerate(('camera','replay')):
            rng=np.random.default_rng(s+98221);torch.manual_seed(s+771)
            model=SweepReader().cuda()
            model.load_state_dict(torch.load(directory/f'{s}-paint.pt',map_location='cpu',weights_only=True))
            opt=torch.optim.AdamW(model.parameters(),lr=.00018,weight_decay=.002)
            schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.000025)
            for step in range(steps):
                idx=np.concatenate([rng.choice(group,2,replace=True) for group in bins])
                ci=[rng.choice(group[i]) for group,num in zip(groups,(4,2)) for i in rng.integers(len(group),size=num)]
                rgb=torch.cat([sim[idx,rng.integers(4,size=len(idx))],camera[ci]]).permute(0,1,4,2,3).float()/127.5-1
                a=points[idx].clone();b=marks[ci].clone()
                valid=torch.arange(a.shape[2],device='cuda')[None,:]<torch.as_tensor(counts[idx],device='cuda')[:,None]
                for axis,dim,size in ((0,-1,320),(1,-2,180)):
                    if rng.integers(2):
                        rgb=rgb.flip((dim,));a[...,axis]=size-1-a[...,axis];b[...,axis]=size-1-b[...,axis]
                out=model(rgb)
                sim_loss=objective(out[:6],a,valid);real_loss=camera_loss(out[6:],b,4)
                loss=sim_loss+(.6 if arm=='camera' else 0.)*real_loss
                opt.zero_grad(set_to_none=True);loss.backward();opt.step();schedule.step()
                if (step+1)%50==0:print('operator_step',(2*s+ai)*steps+step+1,'loss',float(loss.detach()),flush=True)
            torch.save(model.cpu().state_dict(),dest/f'{s}-{arm}.pt')
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('directory',type=Path);parser.add_argument('dest',type=Path)
    args=parser.parse_args();fit(args.directory,args.dest)
