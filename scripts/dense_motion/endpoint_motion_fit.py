"""Learn a reversal-invariant grouping readout with and without tracked endpoint geometry."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from dense_motion.direction_curriculum_fit import verify
from dense_motion.binding_curves_fit import save

ARMS=('appearance','trajectory')
END=8000
LOCK='endpoint-motion-lock.json'


def inputs(features,available,coords):
    feat,vis,pts=[torch.as_tensor(a,dtype=torch.float32) for a in (features,available,coords)]
    assert feat.shape[-2:]==(5,49) and pts.shape==(*vis.shape,2,2)
    mask=vis[...,None,None]
    center=(pts*mask).sum((-3,-2),keepdim=True)/(2*mask.sum(-3,keepdim=True).clamp_min(1))
    xy=4*(pts-center)*mask
    return torch.cat((feat*vis[...,None],vis[...,None],xy.flatten(-2)),dim=-1)


def swap_endpoints(x):
    return torch.cat((x[...,:50],x[...,52:54],x[...,50:52]),dim=-1)


class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Flatten(),nn.Linear(270,64),nn.SiLU(),nn.Linear(64,1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self,x):
        vis=x[:,:,49]
        base=4*x[:,:,0].sum(1)/vis.sum(1).clamp_min(1)
        swapped=swap_endpoints(x)
        views=torch.cat((x,x.flip((1,)),swapped,swapped.flip((1,))))
        residual=self.net(views).reshape(4,len(x)).mean(0)
        return base+residual


def control(x,arm):
    if arm=='trajectory':return x
    if arm!='appearance':raise ValueError(arm)
    return torch.cat((x[...,:50],torch.zeros_like(x[...,50:])),dim=-1)


def qualify(root):
    dest=root/'upload';dest.mkdir(exist_ok=True);previous=root.parent/'direction-balanced-practice'
    summary={}
    for s in (0,1):
        obs=[];ids=[]
        for c in range(4):
            with np.load(root/f'{c}-{s}.npz') as z, np.load(previous/'train'/f'{c}-{s}.npz') as old:
                np.testing.assert_array_equal(z['key'],old['key']);np.testing.assert_array_equal(z['ids'],old['ids'])
                ids.extend(z['ids']);x=old['x']
                available=x[:,:,1:6]
                start=x[:,:,None,6:55]
                later=start+x[:,:,55:].reshape(-1,2,4,49)
                feat=np.concatenate((start,later),axis=2)
                obs.append(inputs(feat,available,z['geometry']))
        x=torch.cat(obs);assert len(set(ids))==192 and x.shape[1:]==(2,5,54) and torch.isfinite(x).all()
        assert (x[:,:,:,50:].abs().amax((2,3))>0).all()
        with np.load(previous/'upload'/f'{s}.npz') as old:
            assert len(old['y'])==len(x)
            np.savez_compressed(dest/f'{s}.npz',x=x.numpy(),y=old['y'],pool=old['pool'],count=old['count'])
        probe=x[:50,0];torch.manual_seed(478914+s);net=Reader()
        # Nonzero residual tests symmetry of the actual learnable branch.
        nn.init.normal_(net.net[-1].weight,std=.2)
        with torch.no_grad():
            for arm in ARMS:
                base=control(probe,arm);score=net(base)
                torch.testing.assert_close(score,net(base.flip((1,))),rtol=1.e-5,atol=1.e-5)
                torch.testing.assert_close(score,net(swap_endpoints(base)),rtol=1.e-5,atol=1.e-5)
        summary[s]=dict(layouts=len(ids),physical_pairs=len(x),both_directions_all_five=int((x[:,:,:,49]>0).all((1,2)).sum()),symmetry_checked=50)
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(dest.iterdir())}
    assert len(hashes)==2
    Path(__file__).with_name(LOCK).write_text(json.dumps(hashes,indent=2)+'\n')
    (root/'coverage.json').write_text(json.dumps(summary,indent=2)+'\n')


def fit(source,dest):
    verify(source,LOCK);dest.mkdir(parents=True,exist_ok=True)
    for s in (0,1):
        b=np.load(source/f'{s}.npz');x=torch.from_numpy(b['x']).cuda();y=torch.from_numpy(b['y']).cuda()
        table,count=b['pool'],b['count']
        for j,arm in enumerate(ARMS):
            if (dest/f'{s}-{arm}-{END}.pt').exists():continue
            torch.manual_seed(478914+s);net=Reader().cuda();data=control(x,arm)
            rng=np.random.default_rng(468913+s);flip=np.random.default_rng(468735+s)
            opt=torch.optim.AdamW(net.parameters(),lr=.0003)
            for step in range(1,END+1):
                cells=rng.integers(len(count),size=96);ix=table[cells,(rng.random(96)*count[cells]).astype(int)]
                d=flip.integers(2,size=96)
                score=net(data[ix,d]);losses=nn.functional.binary_cross_entropy_with_logits(score,y[ix],reduction='none')
                err=(losses*torch.as_tensor(count[cells]>0,device=x.device)).mean()
                opt.zero_grad(set_to_none=True);err.backward();opt.step()
                if step%500==0:
                    assert torch.isfinite(err)
                    print('endpoint_step',(2*s+j)*END+step,s,arm,float(err.detach()),flush=True)
                if step in (2000,END):save(dest/f'{s}-{arm}-{step}.pt',net.state_dict())

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('out',nargs='?',type=Path);a=p.parse_args()
    if a.out:fit(a.root,a.out)
    else:qualify(a.root)
