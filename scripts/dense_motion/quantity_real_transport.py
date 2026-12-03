"""Locate a single unit or abstain by reconstructing paired real RGB observations."""
import math
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn


class WindowReader(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3,24,5,stride=2,padding=2),nn.ReLU(),
            nn.Conv2d(24,32,5,stride=2,padding=2),nn.ReLU(),
            nn.Conv2d(32,32,3,padding=1),nn.ReLU(),
            nn.Conv2d(32,32,3,padding=2,dilation=2),nn.ReLU(),
            nn.Conv2d(32,1,1))
        for name,length in [('gy',96),('gx',128)]:
            centers=4*torch.arange(length//4)+1.5
            delta=torch.arange(length)[:,None]-centers[None,:]
            self.register_buffer(name,torch.exp(-delta.square()/(2*8**2)))

    def distribution(self,rgb):
        logits=self.encoder(rgb).flatten(1)-math.log(24*32)
        null=torch.zeros_like(logits[:,:1])
        return torch.softmax(torch.cat([logits,null],dim=1),dim=1)[:,:-1].reshape(-1,24,32)

    def forward(self,rgb):
        p=self.distribution(rgb)
        window=(self.gy@p@self.gx.T).unsqueeze(1)
        return window,p.sum((1,2))

    def locate(self,rgb):
        p=self.distribution(rgb)
        peak=p.flatten(1).argmax(1)
        return torch.stack((4*(peak//32)+1.5,4*(peak%32)+1.5,p.sum((1,2))),dim=1)


def load_data(folder,device):
    with np.load(folder/'photos.npz') as a:
        occupied=torch.from_numpy(a['occupied']).to(device).permute(0,1,4,2,3)
        empty=torch.from_numpy(a['empty']).to(device).permute(0,3,1,2)
    return occupied,empty


def draw_batch(data,rng):
    views,empty=data
    device=views.device
    groups=rng.integers(len(empty),size=4)
    poses=np.stack([rng.choice(16,8,replace=False) for _ in groups])
    other=np.stack([np.roll(p,k) for p,k in zip(poses,rng.integers(1,8,size=4))])
    modes=rng.integers(5,size=4)
    group=groups[:,None]
    ref=empty[groups,None].expand(-1,8,-1,-1,-1)
    first=views[group,poses];next_view=views[group,other]
    def condition(mask):return torch.as_tensor(mask,device=device)[:,None,None,None,None]
    # empty→object, object→empty, rearranged, repeated object, repeated empty
    source=torch.where(condition(np.isin(modes,[0,4])),ref,first)
    target=torch.where(condition(np.isin(modes,[1,4])),ref,torch.where(condition(modes==2),next_view,first))
    flip=condition(rng.integers(2,size=4).astype(bool))
    gain=torch.as_tensor(rng.uniform(.85,1.15,size=(4,1,1,1,1)),dtype=torch.float32,device=device)
    def augment(x):
        return ((torch.where(flip,x.flip([-1]),x).float()/255)*gain).clamp(0,1).flatten(0,1)
    shifts=rng.integers(1,8,size=4)
    perm=np.concatenate([8*i+np.roll(np.arange(8),shift) for i,shift in enumerate(shifts)])
    return augment(source),augment(target),augment(ref),torch.as_tensor(perm,device=device)


def reconstruction_loss(reader,batch,arm,decoder="original"):
    source,target,empty,perm=batch
    windows,active=reader(torch.cat([source,target]))
    start,finish=windows.chunk(2)
    if arm=='shuffled':
        start,finish=start[perm],finish[perm]
    if decoder=="additive":
        predicted=empty+(1-start)*(source-empty)+finish*(target-empty)
    elif decoder=="original":
        remaining=source*(1-start)+empty*start
        predicted=remaining*(1-finish)+target*finish
    else:
        raise ValueError(f"Unknown decoder {decoder!r}")
    weight=1+4*(source-target).abs().amax(1)
    error=(predicted-target).abs().mean(1)*weight
    return (error.sum((1,2))/weight.sum((1,2))).mean()+.0005*active.mean()


def fit(folder,out,decoder="original"):
    data=load_data(folder,'cuda')
    out.mkdir(parents=True,exist_ok=True)
    progress=0
    for seed in (0,1):
        for arm in ('aligned','shuffled'):
            torch.manual_seed(924100+seed)
            model=WindowReader().cuda()
            paths={t:out/f'{seed}-{arm}-{t}.pt' for t in (2400,9600)}
            if all(p.exists() for p in paths.values()):
                for path in paths.values():
                    state=torch.load(path,map_location='cpu',weights_only=True)
                    model.load_state_dict(state)
                    if not all(t.isfinite().all() for t in state.values()):raise ValueError(path.name)
                progress+=9600
                print('operator_step',progress,flush=True)
                continue
            rng=np.random.default_rng(924100+seed)
            opt=torch.optim.Adam(model.parameters(),lr=.001)
            for step in range(1,9601):
                loss=reconstruction_loss(model,draw_batch(data,rng),arm,decoder)
                opt.zero_grad();loss.backward();opt.step()
                progress+=1
                if step%200==0:print('operator_step',progress,flush=True)
                if step in paths:
                    temp=paths[step].with_suffix('.partial')
                    torch.save(model.state_dict(),temp);temp.replace(paths[step])

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--decoder',choices=('original','additive'),default='original')
    args=parser.parse_args()
    fit(args.folder,args.out,args.decoder)
