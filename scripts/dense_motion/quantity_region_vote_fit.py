"""Learn foreground and same-object links from independently removed RGB regions."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from dense_motion.quantity_real_vote_fit import VoteReader,objective
from dense_motion.quantity_removal_vote_fit import set_loss

DIRECTIONS=((0,1),(1,0),(1,1),(1,-1))


class RegionReader(VoteReader):
    def __init__(self):
        super().__init__()
        self.regions=nn.Conv2d(self.map[-1].in_channels,5,1)

    def fields(self,image,empty):
        features=self.map[:-1](torch.cat((image,image-empty),dim=1))
        return self.map[-1](features)[:,0],self.regions(features)


def relation_targets(ids):
    occupied=ids>0
    pairs=[];same=[]
    for dy,dx in DIRECTIONS:
        neighbor=torch.roll(ids,(-dy,-dx),dims=(-2,-1))
        valid=occupied&(neighbor>0)
        if dy:valid[:,-dy:,:]=False
        if dx>0:valid[:,:,-dx:]=False
        if dx<0:valid[:,:,:-dx]=False
        pairs.append(valid);same.append(valid&(neighbor==ids))
    return occupied,torch.stack(pairs,1),torch.stack(same,1)


def balanced(logit,positive,negative):
    def average(values,mask):
        return (values*mask).sum()/mask.sum().clamp_min(1)
    return .5*(average(F.softplus(-logit),positive)+average(F.softplus(logit),negative))


def fit(folder,out,device='cuda',updates=2000):
    out.mkdir(exist_ok=True,parents=True)
    lock=json.loads(Path(__file__).with_name('removal-vote-lock.json').read_text())
    lock['regions.npz']='3ab5bcb65e09bd512198a8076883005e0337b630f5fee8d20d3f51185f21a2e4'
    for name,digest in lock.items():assert hashlib.sha256((folder/name).read_bytes()).hexdigest()==digest
    tensor=lambda a:torch.as_tensor(a,device=device)
    with np.load(folder/'removal.npz') as f:
        snapshots=tensor(f['images']).permute(0,3,1,2).float()/255
        empty=tensor(f['empty']).permute(0,3,1,2).float()/255
        points=tensor(f['points']);shuffled=tensor(f['control'])
    with np.load(folder/'regions.npz') as f:
        occupied,valid,same=relation_targets(tensor(f['ids']))
        assert np.array_equal(f['control'],shuffled.cpu().numpy())
    with np.load(folder/'real-localized.npz') as f:
        real=tensor(f['scenes']).permute(0,1,2,5,3,4).float()/255
    targets=json.loads(Path(__file__).with_name('real-vote-targets.json').read_text())
    mark=tensor(targets['points'])[:,:,:,0];rect=tensor(targets['rectangles'])[:,:,:,0]
    history=[]
    for seed in (0,1):
        for arm,name in enumerate(('aligned','shuffled')):
            torch.manual_seed(16241+seed);rng=np.random.default_rng(15219+seed)
            net=RegionReader().to(device)
            previous=torch.load(folder/f'{seed}-aligned.pt',map_location=device,weights_only=True)
            net.map.load_state_dict({k.removeprefix('map.'):v for k,v in previous.items()})
            opt=torch.optim.AdamW(net.parameters(),lr=.00025,weight_decay=.0001);log=[]
            for step in range(1,updates+1):
                g=rng.integers(19,size=8);v=rng.integers(2,size=8);i=rng.integers(10,size=8)
                idx=tensor(rng.integers(len(points),size=8));gain=float(rng.uniform(.9,1.1))
                b,h,e=[(real[g,v,k]*gain).clamp(0,1) for k in (i,i+1,0)]
                replay=objective(net,b,h,e,mark[g,v,i],rect[g,v,i])
                logits,fields=net.fields((snapshots[idx]*gain).clamp(0,1),(empty[idx]*gain).clamp(0,1))
                point=set_loss(logits,points[idx])
                labels=shuffled[idx] if arm else idx
                foreground=balanced(fields[:,0],occupied[labels],~occupied[labels])
                link=balanced(fields[:,1:],same[labels],valid[labels]&~same[labels])
                loss=replay+point+foreground+link
                opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),10);opt.step()
                if step%250==0 or step==updates:
                    values=[float(z.detach()) for z in (replay,point,foreground,link)];assert np.isfinite(values).all()
                    log.append([step,*values]);print('operator_step',(2*seed+arm)*updates+step,*values,flush=True)
            torch.save(net.cpu().state_dict(),out/f'{seed}-{name}.pt');history.append(dict(seed=seed,arm=name,loss=log))
    (out/'fit.json').write_text(json.dumps(history,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('data',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    fit(a.data,a.out)
