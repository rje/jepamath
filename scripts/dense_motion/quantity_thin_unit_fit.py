"""Matched fine-tuning with ordinary replay and geometrically paired visual removals."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from dense_motion.quantity_density_fit import network


def source(folder,name,checksum):
    path=folder/name
    assert hashlib.sha256(path.read_bytes()).hexdigest()==Path(__file__).with_name(checksum).read_text().strip()
    with np.load(path) as f:
        return {k:torch.from_numpy(f[k]).cuda().float() for k in ('before','after','patches','centers')}


def fit(folder,out):
    new=source(folder,'paired-removals.npz','thin-unit-source.sha256')
    old=source(folder,'contexts.npz','high-stock-inputs.sha256')
    out.mkdir(parents=True,exist_ok=True)
    yy,xx=torch.meshgrid(torch.arange(32,device='cuda'),torch.arange(32,device='cuda'),indexing='ij')
    pos=torch.arange(48,device='cuda');families=pos[24:]%2;log=[]
    for seed in (0,1):
        for arm,name in enumerate(('ordinary','mixed')):
            net=network().cuda()
            net.load_state_dict(torch.load(folder/f'{seed}-context.pt',weights_only=True,map_location='cpu'))
            opt=torch.optim.Adam(net.parameters(),lr=.0002)
            rng=torch.Generator(device='cuda').manual_seed(1998+seed)
            for step in range(1,1001):
                idx=torch.randint(768,(48,),generator=rng,device='cuda')
                def gather(key):
                    return torch.cat([new[key][arm,idx[:24]],old[key][families,idx[24:]]])
                center=gather('centers')
                d=(yy-center[:,0,None,None]).square()+(xx-center[:,1,None,None]).square()
                target=(-d/(2*1.5**2)).exp()[:,None]
                context=((pos//2+step)%2==0)[:,None,None]
                x=torch.where(context,gather('before'),gather('patches'))
                y=torch.where(context,gather('after'),0.)
                a,b=net(torch.cat([x,y])[:,None]/48).square().chunk(2)
                delta=a-b
                loss=((delta-target).square().sum((1,2,3))/target.square().sum((1,2,3))).mean()
                loss+=.2*(delta.sum((1,2,3))/target.sum((1,2,3))-1).square().mean()
                opt.zero_grad(set_to_none=True);loss.backward();opt.step()
                if step%200==0:
                    assert torch.isfinite(loss)
                    print('operator_step',(seed*2+arm)*1000+step,flush=True)
            torch.save(net.cpu().state_dict(),out/f'{seed}-{name}.pt')
            log.append(dict(seed=seed,arm=name,steps=step,loss=float(loss.detach())))
    (out/'fit.json').write_text(json.dumps(log,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('data',type=Path);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();fit(a.data,a.out)
