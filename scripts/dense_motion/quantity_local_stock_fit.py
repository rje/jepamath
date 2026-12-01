"""Separate effects of real acquisition diversity and localized unit supervision."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from dense_motion.quantity_scene_stock import StockReader
from dense_motion.quantity_panel_stock_fit import replay


def exchanges(scenes,boxes,rng,nlayouts):
    take=8
    group=(rng.random(take)*nlayouts).astype(int)
    view=rng.integers(2,size=take);step=rng.integers(10,size=take)
    before=scenes[group,view,step];after=scenes[group,view,step+1]
    bg=scenes[group,view,0]
    rect=boxes[group,view,step]
    y=torch.arange(before.shape[-2],device=before.device)[None,:,None]
    x=torch.arange(before.shape[-1],device=before.device)[None,None,:]
    y0,y1,x0,x1=[p[:,None,None] for p in rect.unbind(-1)]
    patch=((y>=y0)&(y<y1)&(x>=x0)&(x<x1))[:,None]
    return before,torch.where(patch,after,before),torch.where(patch,before,after),after,bg


def fit(folder,out):
    path=folder/'real-localized.npz'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==Path(__file__).with_name('local-real-stock.sha256').read_text().strip()
    with np.load(path) as f:
        frames=torch.from_numpy(f['scenes']).cuda().permute(0,1,2,5,3,4).float()/255
        boxes=torch.from_numpy(f['boxes']).cuda()
    out.mkdir(exist_ok=True,parents=True);log=[]
    first,last=torch.triu_indices(11,11,offset=2,device='cuda')
    for seed in (0,1):
        for arm,(nlayouts,local) in enumerate(((7,False),(7,True),(19,False),(19,True))):
            name=f'{nlayouts}-'+('local' if local else 'ordinary')
            net=StockReader().cuda()
            net.load_state_dict(torch.load(folder/f'{seed}-aligned.pt',map_location='cpu',weights_only=True))
            opt=torch.optim.AdamW(net.parameters(),lr=.0001,weight_decay=.0001)
            rng=np.random.default_rng(17800+seed);progress=[]
            for step in range(1,2001):
                raw=0.
                for quantile in rng.random(2):
                    idx=int(quantile*nlayouts)
                    raw+=.5*replay(net,frames,rng,first,last,layout=idx)
                before,obj,other,after,bg=exchanges(frames,boxes,rng,nlayouts)
                v,o,b,a=net(torch.cat([before,obj,other,after]),bg.repeat(4,1,1,1)).chunk(4)
                natural=(a-v-1).square().mean()
                target=torch.stack((o-v-1,a-b-1,b-v,a-o)).square().mean()
                loss=raw+natural+float(local)*target
                opt.zero_grad(set_to_none=True);loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),10);opt.step()
                if step%250==0:
                    assert torch.isfinite(loss)
                    progress.append([step,*[float(t.detach()) for t in (raw,natural,target)]])
                    print('operator_step',(4*seed+arm)*2000+step,progress[-1],flush=True)
            torch.save(net.cpu().state_dict(),out/f'{seed}-{name}.pt')
            log.append(dict(seed=seed,arm=name,progress=progress))
    (out/'fit.json').write_text(json.dumps(log,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('data',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    fit(a.data,a.out)
