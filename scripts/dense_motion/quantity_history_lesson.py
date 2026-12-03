"""Compare net and ever-moved motion targets using identical five-view histories."""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
import torch
from dense_motion.quantity_three_lesson import load_bank
from dense_motion.quantity_sweep_student import SweepReader, objective, targets

def fit(data,out,steps=2000,device='cuda',varied_timing=False):
    out.mkdir(exist_ok=True,parents=True)
    sweep,ms,_=load_bank(data/'replay.npz',device); strokes,mt,_=load_bank(data/'mixed.npz',device)
    histories,mh,_=load_bank(data/'training.npz',device)
    with np.load(data/'training.npz') as z:ever=torch.from_numpy(z['ever']).to(device)
    for seed in (0,1):
        arms=('varied',) if varied_timing else ('net','ever')
        for idx,arm in enumerate(arms):
            torch.manual_seed(28019+seed);rng=np.random.default_rng(17001+seed)
            net=SweepReader().to(device);net.load_state_dict(torch.load(data/f'{seed}-mixed.pt',map_location=device,weights_only=True))
            timing=np.random.default_rng(68139+seed)
            schedules=torch.tensor([[0,2,1,3,4],[0,1,2,3,4],[0,1,3,2,4]],device=device)
            opt=torch.optim.AdamW(net.parameters(),lr=.0003,weight_decay=.002)
            scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00004)
            for step in range(steps):
                i=rng.integers(len(sweep),size=3);j=rng.integers(len(strokes),size=3);k=rng.integers(len(histories),size=6)
                replay=histories[k]
                if varied_timing:
                    order=schedules[timing.integers(3,size=len(k))]
                    replay=replay[torch.arange(len(k),device=device)[:,None],order]
                x=torch.cat((sweep[i],strokes[j],replay)).float()/127.5-1
                p=torch.cat((ms[i],mt[j],mh[k]))
                motion=torch.cat((targets(p[:6]),ever[k])) if arm!='net' else None
                for axis,dim,size in ((0,-1,320),(1,-2,180)):
                    if rng.integers(2):x=x.flip((dim,));p[...,axis]=size-1-p[...,axis]
                gain=torch.tensor(rng.uniform(.87,1.13,(12,1,3,1,1)),device=device,dtype=x.dtype)
                bias=torch.tensor(rng.uniform(-.07,.07,(12,1,3,1,1)),device=device,dtype=x.dtype)
                loss=objective(net((x*gain+bias).clamp(-1,1)),p,motion_targets=motion)
                opt.zero_grad(set_to_none=True);loss.backward();opt.step();scheduler.step()
                if (step+1)%50==0 or step+1==steps:
                    print('history_step',(len(arms)*seed+idx)*steps+step+1,'loss',float(loss.detach()),flush=True)
            torch.save(net.cpu().state_dict(),out/f'{seed}-{arm}.pt')
if __name__=='__main__':
    p=ArgumentParser();p.add_argument('data',type=Path);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--varied-timing',action='store_true')
    args=p.parse_args();fit(args.data,args.out,varied_timing=args.varied_timing)
