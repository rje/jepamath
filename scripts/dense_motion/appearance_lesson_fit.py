"""Predict shared departures from a small native RGB patch of each candidate pair."""
import argparse
from pathlib import Path
import numpy as np
import torch
from torch import nn
from dense_motion.crowded_binding_fit import read
from dense_motion.binding_curves_fit import save
from dense_motion.direction_curriculum_fit import verify

ARMS=('full','rgb','shuffled')
END=32000


def model():
    return nn.Sequential(nn.Conv2d(6,12,3,padding=1),nn.SiLU(),nn.AvgPool2d(2),
                         nn.Conv2d(12,16,3,padding=1),nn.SiLU(),nn.AvgPool2d(2),
                         nn.Flatten(),nn.Linear(16*4*6,48),nn.SiLU(),nn.Linear(48,1))


def inputs(u,arm):
    rgb=u[:,:3].float()
    d=(rgb-u[:,3:].float())/32
    if arm=='rgb':d=torch.zeros_like(d)
    return torch.cat((rgb/127.5-1,d.clamp(-4,4)),dim=1)


def augment(x,flips):
    x=torch.where(flips[0,:,None,None,None],x.flip((-1,)),x)
    return torch.where(flips[1,:,None,None,None],x.flip((-2,)),x)


def targets(bank,s):
    valid=np.isfinite(bank['y']);ids=bank['key'][valid,0]
    true=bank['y'][valid].astype(np.float32);shuffled=true.copy()
    rng=np.random.default_rng(425091+s)
    for ident in np.unique(ids):
        mask=ids==ident
        shuffled[mask]=rng.permutation(true[mask])
    return valid,true,shuffled


def train(root,out):
    verify(root,'appearance-lesson-lock.json')
    out.mkdir(exist_ok=True,parents=True)
    for s in (0,1):
        b=read(root,s);valid,true,shuffled=targets(b,s)
        assert len(np.unique(b['ids']))==len(b['ids'])==192 and np.all(b['ids']//1000000==421)
        bank=torch.from_numpy(b['x'][valid]).cuda()
        for j,arm in enumerate(ARMS):
            dest=out/f'{s}-{arm}.pt'
            if dest.exists():continue
            torch.manual_seed(425154+s)
            rng=np.random.default_rng(425193+s)
            net=model().cuda();opt=torch.optim.AdamW(net.parameters(),lr=.0005)
            y=torch.from_numpy(shuffled if arm=='shuffled' else true).cuda()
            data=inputs(bank,arm)
            for step in range(1,END+1):
                ix=rng.integers(len(data),size=64)
                flip=torch.from_numpy(rng.random((2,64))<.5).to(data.device)
                x=augment(data[ix],flip)
                pred=net(x).flatten()
                loss=nn.functional.binary_cross_entropy_with_logits(pred,y[ix])
                opt.zero_grad(set_to_none=True);loss.backward();opt.step()
                if step%500==0:
                    assert torch.isfinite(loss)
                    print('appearance_step',END*(s*len(ARMS)+j)+step,s,arm,float(loss.detach()),flush=True)
            save(dest,net.state_dict())


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();train(a.root,a.out)
