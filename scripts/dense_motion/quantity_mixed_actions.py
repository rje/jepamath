"""Compare matched whole-video practice on a familiar or a second robot action."""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
import torch
from dense_motion.quantity_three_lesson import load_bank
from dense_motion.quantity_sweep_student import SweepReader, objective


def groups(labels):
    count=(np.linalg.norm(labels[:,1]-labels[:,0],axis=-1)>12).sum(1)
    assert count.max()<=3
    return [np.flatnonzero(count==n) for n in range(4)]


def draw(groups_by_count, classes, rng):
    return [group[rng.integers(len(group))] for group in (groups_by_count[c] for c in classes)]


def fit(data,out,steps=3000,device='cuda'):
    out.mkdir(exist_ok=True,parents=True)
    common,common_marks,_=load_bank(data/'common.npz',device)
    common_groups=groups(common_marks.cpu().numpy())
    for s in (0,1):
        for ai,arm in enumerate(('replay','mixed')):
            bank,marks,_=load_bank(data/(arm+'.npz'),device)
            new_groups=groups(marks.cpu().numpy())
            torch.manual_seed(47300+s);rng=np.random.default_rng(48002+s)
            net=SweepReader().to(device)
            net.load_state_dict(torch.load(data/f'{s}-extended.pt',weights_only=True,map_location=device))
            opt=torch.optim.AdamW(net.parameters(),lr=.0003,weight_decay=.002)
            scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00004)
            for step in range(steps):
                a=draw(common_groups,rng.integers(4,size=6),rng)
                b=draw(new_groups,rng.integers(4,size=6),rng)
                x=torch.cat((common[a],bank[b])).float()/127.5-1
                p=torch.cat((common_marks[a],marks[b]))
                for axis,dim,size in ((0,-1,320),(1,-2,180)):
                    if rng.integers(2):x=x.flip((dim,));p[...,axis]=size-1-p[...,axis]
                gain=torch.tensor(rng.uniform(.87,1.13,(12,1,3,1,1)),device=device,dtype=x.dtype)
                bias=torch.tensor(rng.uniform(-.07,.07,(12,1,3,1,1)),device=device,dtype=x.dtype)
                loss=objective(net((x*gain+bias).clamp(-1,1)),p)
                opt.zero_grad(set_to_none=True);loss.backward();opt.step();scheduler.step()
                if step+1==1000:torch.save(net.state_dict(),out/f'{s}-{arm}-1000.pt')
                if (step+1)%50==0 or step+1==steps:
                    print('action_step',(2*s+ai)*steps+step+1,'loss',float(loss.detach()),flush=True)
            torch.save(net.cpu().state_dict(),out/f'{s}-{arm}.pt')


if __name__=='__main__':
    parser=ArgumentParser();parser.add_argument('data',type=Path);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();fit(args.data,args.out)
