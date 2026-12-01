"""Learn a per-object visual unit and its location from physical disappearance crops."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn


def network():
    layers=[]
    for j,dilation in enumerate((1,2,4,4,1)):
        layers.append(nn.Conv2d(1 if j==0 else 12,1 if j==4 else 12,3,padding=dilation,dilation=dilation,bias=False))
        if j<4:layers.append(nn.ReLU())
    return nn.Sequential(*layers)


def fit(data,out,context=False,high_stock=False):
    path=data/('contexts.npz' if context else 'patches.npz')
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    checksum='high-stock-inputs.sha256' if high_stock else ('context-inputs.sha256' if context else 'density-inputs.sha256')
    assert digest==Path(__file__).with_name(checksum).read_text().strip()
    torch.set_num_threads(1)
    dev=torch.device('cuda')
    with np.load(path) as z:
        x=torch.tensor(z['patches'],device=dev,dtype=torch.float32)[:,:,None]/48
        centers=torch.tensor(z['centers'],device=dev,dtype=torch.float32)
        if context:
            full,reduced=[torch.tensor(z[k],device=dev,dtype=torch.float32)[:,:,None]/48 for k in ('before','after')]
    assert x.shape==(2,768,1,32,32)
    axis=torch.arange(32,device=dev)
    yy,xx=torch.meshgrid(axis,axis,indexing='ij')
    dist=(yy-centers[...,0,None,None]).square()+(xx-centers[...,1,None,None]).square()
    target=(-dist/(2*1.5**2)).exp().unsqueeze(2)
    out.mkdir(parents=True,exist_ok=True)
    arms=('context',) if context else ('mixed','cylinder')
    for seed in range(2):
        for arm in arms:
            torch.manual_seed(778+seed);net=network().to(dev)
            opt=torch.optim.Adam(net.parameters(),lr=.001)
            rand=torch.Generator(device=dev).manual_seed(1878+seed)
            for i in range(1,2501):
                idx=torch.randint(x.shape[1],(48,),device=dev,generator=rand)
                family=torch.arange(48,device=dev)%2 if arm!='cylinder' else torch.zeros_like(idx)
                wanted=target[family,idx]
                if context:
                    # Alternate the context half across source settings. Source index draws stay paired.
                    use=((torch.arange(48,device=dev)//2+i)%2==0)[:,None,None,None]
                    input_full=torch.where(use,full[family,idx],x[family,idx])
                    input_reduced=torch.where(use,reduced[family,idx],0.)
                    a,b=net(torch.cat([input_full,input_reduced])).square().chunk(2)
                    heat=a-b
                else:heat=net(x[family,idx]).square()
                loss=((heat-wanted).square().sum((1,2,3))/wanted.square().sum((1,2,3))).mean()
                loss=loss+.2*(heat.sum((1,2,3))/wanted.sum((1,2,3))-1).square().mean()
                opt.zero_grad(set_to_none=True);loss.backward();opt.step()
                if i%250==0:
                    assert torch.isfinite(loss)
                    print('operator_step',(len(arms)*seed+int(arm=='cylinder'))*2500+i,float(loss.detach()),flush=True)
            torch.save(net.cpu().state_dict(),out/f'{seed}-{arm}.pt')
    (out/'fit.json').write_text(json.dumps(dict(sha256=digest,steps=2500,seeds=2,arms=arms))+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('data',type=Path);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--context',action='store_true');p.add_argument('--high-stock',action='store_true');a=p.parse_args();fit(a.data,a.out,a.context or a.high_stock,a.high_stock)
