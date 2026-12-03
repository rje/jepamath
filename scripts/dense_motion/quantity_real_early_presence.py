"""Train absolute early inventories while varying when observation begins."""
from pathlib import Path
import sys

import numpy as np
import torch
from dense_motion.quantity_partial_stock_fit import StockReader,loss_for


def load_data(base,early,device):
    with np.load(base/'lessons.npz') as archive:
        core=np.flatnonzero(~archive['partial'])
        orig=archive['films'][core]
        needed=np.unique(orig[orig>=0])
        rgb=archive['images'][needed]
        def tensor(a):return torch.from_numpy(a).to(device)
        data=dict(films=np.where(orig<0,-1,np.searchsorted(needed,orig)),n=archive['n'][core],
                  images=tensor(rgb).permute(0,3,1,2),masks=tensor(archive['masks'][core,0]),
                  offsets=tensor(archive['offsets'][core,0]),background=tensor(archive['background'][core]))
    with np.load(early/'early.npz') as a:
        data['starts']=tensor(a['images']).permute(0,1,4,2,3)
        data['early_masks']=tensor(a['masks'])
        data['early_offsets']=tensor(a['offsets'])
    return data


def update_loss(net,d,rng,arm):
    dev=d['images'].device
    view=rng.integers(len(d['starts']),size=12)
    end=rng.integers(3,size=12);start=rng.integers(3,size=12)
    if arm=='fixed':start.fill(0)
    ix=rng.choice(len(d['n']),12);n=d['n'][ix]
    mid=1+(rng.random(12)*(n-1)).astype(int)
    flips=torch.as_tensor(rng.integers(2,size=24),device=dev)
    gain=torch.as_tensor(rng.uniform(.8,1.2,(24,1,1,1)),dtype=torch.float32,device=dev)
    def frame(short,long):
        x=torch.cat((d['starts'][view,short],d['images'][d['films'][ix,long]]),dim=0).float()/255
        return (torch.where(flips[:,None,None,None].bool(),x.flip([-1]),x)*gain).clamp(0,1)
    field=net(frame(start,np.zeros_like(n)),frame(start,mid),frame(end,n))
    a=flips[:12];b=flips[12:]
    mask=d['early_masks'][view,end,a]
    early=loss_for(field[:12],mask,d['early_offsets'][view,end,a],torch.ones_like(mask))
    long=loss_for(field[12:],d['masks'][ix,b],d['offsets'][ix,b],d['background'][ix,b])
    return .5*(early+long)


def fit(base,early,output):
    d=load_data(base,early,'cuda')
    output.mkdir(parents=True,exist_ok=True)
    progress=0
    for seed in (0,1):
        for arm in ('fixed','varied'):
            torch.manual_seed(20500+seed)
            net=StockReader().cuda()
            paths={t:output/f'{seed}-{arm}-{t}.pt' for t in (2400,9600)}
            if all(p.exists() for p in paths.values()):
                for p in paths.values():
                    state=torch.load(p,map_location='cpu',weights_only=True)
                    net.load_state_dict(state)
                    if not all(torch.isfinite(v).all() for v in state.values()):raise ValueError(p.name)
                progress+=9600;print('operator_step',progress,flush=True);continue
            rng=np.random.default_rng(20500+seed)
            opt=torch.optim.Adam(net.parameters(),lr=.001)
            for step in range(1,9601):
                opt.zero_grad();loss=update_loss(net,d,rng,arm);loss.backward();opt.step()
                progress+=1
                if step%200==0:print('operator_step',progress,flush=True)
                if step in paths:
                    temp=paths[step].with_suffix('.partial')
                    torch.save(net.state_dict(),temp);temp.replace(paths[step])

if __name__=='__main__':fit(*map(Path,sys.argv[1:]))
