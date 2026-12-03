"""Extend a frozen starting checkpoint with an exposure-matched visual curriculum."""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
import torch
from dense_motion.quantity_sweep_student import SweepReader,objective

def load_bank(path,device):
    with np.load(path) as z:
        frames=torch.from_numpy(z['rgb']).permute(0,1,4,2,3).to(device)
        labels=torch.from_numpy(z['marks']).to(device)
        order={k:z[k] for k in ('restricted','extended') if k in z.files}
    return frames,labels,order

def fit(data,out,steps=500,device='cuda',resume=False):
    out.mkdir(exist_ok=True,parents=True)
    old,old_marks,_=load_bank(data/'mixed.npz',device)
    new,new_marks,orders=load_bank(data/'lessons.npz',device)
    assert len(orders['extended'])==len(orders['restricted'])
    for seed in (0,1):
        for ai,arm in enumerate(('restricted','extended')):
            torch.manual_seed(seed+3291);rng=np.random.default_rng(seed+(97432 if resume else 4372))
            net=SweepReader().to(device)
            checkpoint=data/(f'{seed}-{arm}.pt' if resume else f'{seed}-mixed.pt')
            net.load_state_dict(torch.load(checkpoint,map_location=device,weights_only=True))
            opt=torch.optim.AdamW(net.parameters(),lr=.0003 if resume else .0005,weight_decay=.002)
            scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00004 if resume else .0001)
            for step in range(steps):
                a=rng.integers(len(old),size=6);b=orders[arm][rng.integers(len(orders[arm]),size=6)]
                frames=torch.cat([old[a],new[b]]).float()/127.5-1
                points=torch.cat([old_marks[a],new_marks[b]])
                for axis,dim,size in [(0,-1,320),(1,-2,180)]:
                    if rng.integers(2):
                        frames=frames.flip((dim,));points[...,axis]=size-1-points[...,axis]
                gain=torch.as_tensor(rng.uniform(.87,1.13,(12,1,3,1,1)),device=device,dtype=frames.dtype)
                bias=torch.as_tensor(rng.uniform(-.07,.07,(12,1,3,1,1)),device=device,dtype=frames.dtype)
                loss=objective(net((frames*gain+bias).clamp(-1,1)),points)
                opt.zero_grad(set_to_none=True);loss.backward();opt.step();scheduler.step()
                if resume and step+1==1000:
                    torch.save(net.state_dict(),out/f'{seed}-{arm}-1500.pt')
                if (step+1)%50==0 or step+1==steps:
                    print('lesson_step',(2*seed+ai)*steps+step+1,'loss',float(loss.detach()),flush=True)
            torch.save(net.cpu().state_dict(),out/f'{seed}-{arm}.pt')

if __name__=='__main__':
    p=ArgumentParser();p.add_argument('data',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--steps',type=int,default=500)
    p.add_argument('--resume',action='store_true')
    a=p.parse_args();fit(a.data,a.out,a.steps,resume=a.resume)
