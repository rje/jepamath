"""Train full-frame motion proposals from agreed RGB teacher tracks."""
from pathlib import Path
import argparse
import numpy as np
import torch
from torch.nn import functional as F
from dense_motion.quantity_sweep_student import SweepReader,dense_loss

def objective(output,points,valid):
    batch,_,channels,height,width=output.shape
    coords=points/8
    cell=coords.floor().long()
    ids=cell[...,1].clamp(0,height-1)*width+cell[...,0].clamp(0,width-1)
    values=output.flatten(-2).gather(-1,ids[:,:,None].expand(-1,-1,channels,-1)).transpose(2,3)
    hits=output.new_zeros((batch,2,height*width),dtype=torch.int32)
    hits.scatter_add_(2,ids,valid[:,None].expand(-1,2,-1).int())
    moving=dense_loss(output[:,:,1].flatten(0,1),hits.reshape(-1,height,width)>0)
    def active_mean(term):
        return (term.mean(-1)*valid[:,None]).sum()/(2*valid.sum()).clamp_min(1)
    offset=active_mean(F.smooth_l1_loss(values[...,2:4].sigmoid(),coords-cell,reduction='none',beta=.15))
    motion=active_mean(F.smooth_l1_loss(values[...,4:6],(points.flip((1,))-points)/160,reduction='none',beta=.05))
    emb=F.normalize(values[...,6:],dim=-1)
    affinity=8*emb[:,0]@emb[:,1].transpose(1,2)
    # Batch composition guarantees labelled pairs and at least one two-mover example.
    ix=torch.arange(valid.shape[1],device=valid.device).expand_as(valid)
    def correspondence(matrix):
        scores=matrix.masked_fill(~valid[:,None],-1e4)
        return F.cross_entropy(scores[valid],ix[valid])
    links=(correspondence(affinity)+correspondence(affinity.transpose(1,2)))/2
    return moving+.5*offset+2*motion+.35*links

def fit(folder,dest,steps=500):
    dest.mkdir(parents=True,exist_ok=True)
    with np.load(folder/'fit.npz') as data:
        rgb=torch.from_numpy(data['rgb']).to('cuda')
        marks=torch.from_numpy(data['points']).to('cuda')
        counts=data['count']
    pools=[np.flatnonzero(counts==n) for n in range(3)]
    for seed in (0,1):
        for ai,arm in enumerate(['paint','ordinary']):
            rng=np.random.default_rng(seed+3819);torch.manual_seed(seed+911)
            net=SweepReader().cuda()
            net.load_state_dict(torch.load(folder/f'{seed}-variable.pt',weights_only=True,map_location='cpu'))
            opt=torch.optim.AdamW(net.parameters(),lr=.0004,weight_decay=.002)
            sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00005)
            for step in range(steps):
                ids=np.concatenate([rng.choice(pool,4,replace=True) for pool in pools])
                paints=rng.integers(4,size=len(ids));mode=paints if ai==0 else np.zeros_like(paints)
                batch=rgb[ids,mode].permute(0,1,4,2,3).float()/127.5-1
                target=marks[ids].clone()
                valid=torch.arange(target.shape[2],device='cuda')[None,:]<torch.as_tensor(counts[ids],device='cuda')[:,None]
                for axis,dim,size in ((0,-1,320),(1,-2,180)):
                    if rng.integers(2):
                        batch=batch.flip((dim,));target[...,axis]=size-1-target[...,axis]
                loss=objective(net(batch),target,valid)
                opt.zero_grad(set_to_none=True);loss.backward();opt.step();sched.step()
                if (step+1)%50==0:
                    print('operator_step',(seed*2+ai)*steps+step+1,'loss',float(loss.detach()),flush=True)
            torch.save(net.cpu().state_dict(),dest/f'{seed}-{arm}.pt')
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('folder',type=Path);parser.add_argument('dest',type=Path)
    args=parser.parse_args();fit(args.folder,args.dest)
