"""Fit a shared movie ownership head with the same capacity across curriculum controls."""
import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from dense_motion.direction_curriculum_fit import verify
from dense_motion.shared_ownership_features import WIDTH

ARMS=('mixed_movie','folded_movie','mixed_static')
LOCK='shared-ownership-lock.json'


class Ownership(nn.Module):
    def __init__(self, static=False):
        super().__init__()
        self.static=static
        self.net=nn.Sequential(nn.Linear(5*WIDTH,128),nn.GELU(),nn.Linear(128,64),nn.GELU(),nn.Linear(64,1))
        gain=torch.ones(WIDTH);gain[1]=16.;gain[8:]=2.
        self.register_buffer('gain',gain)

    def forward(self,x):
        x=x.float()
        ref=x[:,:1]
        diff=(x[:,1:]-ref)*self.gain
        if self.static:diff=torch.zeros_like(diff)
        return self.net(torch.cat((ref,diff),1).flatten(1)).flatten()


def prepare(root):
    assert json.loads((root/'source-quality.json').read_text())['qualified']
    folder=root/'upload';folder.mkdir(exist_ok=True)
    stats={};digests={}
    for family,expected in [('mixed_train',64),('cylinder_train',32),('folded612',55),('folded614',63)]:
        paths=sorted((root/'packed'/family).glob('*.npz'))
        if len(paths)!=expected:raise ValueError(f'Incomplete family {family}: {len(paths)}/{expected}')
        data=[[] for _ in range(2)]
        for p in paths:
            with np.load(p) as z:
                x,y=z['x'],z['y'];ends=z['meta'][:,0];seeds=np.repeat(z['key'][:,-2],np.diff(ends,prepend=0))
                for s in (0,1):
                    mask=(seeds==s)&(y>=0)
                    if mask.any():data[s].append((int(p.stem),x[mask],y[mask]))
        for s,records in enumerate(data):
            ids,xx,yy=zip(*records,strict=True)
            dest=folder/f'{family}-{s}.npz'
            targets=np.concatenate(yy);counts=[len(v) for v in yy]
            np.savez_compressed(dest,ids=ids,x=np.concatenate(xx),y=targets,count=counts)
            digests[dest.name]=hashlib.sha256(dest.read_bytes()).hexdigest()
            stats[dest.name]=dict(layouts=len(ids),distinct_labels=len(targets),positive_fraction=targets.mean().item())
    (root/'exposure.json').write_text(json.dumps(stats,indent=2)+'\n')
    Path(__file__).with_name(LOCK).write_text(json.dumps(digests,indent=2)+'\n')


def fit(data,out):
    verify(data,LOCK);out.mkdir(exist_ok=True,parents=True)
    for b,bank in enumerate((612,614)):
        for s in (0,1):
            xx=[];yy=[];spans=[];offset=0
            for family in ('mixed_train','cylinder_train',f'folded{bank}'):
                with np.load(data/f'{family}-{s}.npz') as z:
                    xx.append(torch.from_numpy(z['x']).cuda());yy.append(torch.from_numpy(z['y']).float().cuda())
                    counts=z['count'];spans.append((offset+np.cumsum(counts)-counts,counts));offset+=int(counts.sum())
            x=torch.cat(xx);y=torch.cat(yy);del xx,yy
            for a,arm in enumerate(ARMS):
                dest=out/f'{bank}-{s}-{arm}.pt'
                if dest.exists():continue
                torch.manual_seed(64400+s);rng=np.random.default_rng(64410+s)
                net=Ownership(arm=='mixed_static').cuda()
                optim=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
                for step in range(1,5001):
                    u=rng.random((2,3,32));indices=[]
                    for j,source in enumerate((2,2,2) if arm=='folded_movie' else (0,1,2)):
                        start,count=spans[source]
                        slot=(u[0,j]*len(count)).astype(int)
                        indices.append(start[slot]+(u[1,j]*count[slot]).astype(int))
                    take=torch.from_numpy(np.concatenate(indices)).cuda()
                    loss=nn.functional.binary_cross_entropy_with_logits(net(x[take]),y[take])
                    optim.zero_grad(set_to_none=True);loss.backward();optim.step()
                    if step%500==0:
                        assert torch.isfinite(loss)
                        print('ownership_step',((b*2+s)*3+a)*5000+step,bank,s,arm,step,float(loss.detach()),flush=True)
                tmp=dest.with_suffix('.tmp');torch.save(net.cpu().state_dict(),tmp);tmp.replace(dest)


@lru_cache(maxsize=32)
def fitted(root,bank,seed,arm):
    net=Ownership(arm=='mixed_static')
    net.load_state_dict(torch.load(root/'results'/f'{bank}-{seed}-{arm}.pt',map_location='cpu',weights_only=True))
    return net.eval()


@torch.inference_mode()
def logits(root,banks,seed,arm,x):
    val=torch.from_numpy(x)
    return np.mean([fitted(root,b,seed,arm)(val).numpy() for b in banks],axis=0)


def partition(n,values):
    pairs=np.transpose(np.triu_indices(n,1))
    if len(pairs)!=len(values):raise ValueError('Expected one ownership logit for each region pair')
    scores=np.zeros((n,n));scores[tuple(pairs.T)]=values;scores+=scores.T.copy()
    groups=[[i] for i in range(n)]
    while len(groups)>1:
        best=0.;selected=None
        for i,left in enumerate(groups):
            for j in range(i+1,len(groups)):
                mean=scores[np.ix_(left,groups[j])].mean()
                if mean>best:best=mean;selected=(i,j)
        if selected is None:break
        i,j=selected;groups[i]+=groups.pop(j)
    result=np.zeros(n,int)
    for i,group in enumerate(groups):result[group]=i
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('data',type=Path);p.add_argument('out',type=Path,nargs='?')
    p.add_argument('--prepare',action='store_true');args=p.parse_args()
    if args.prepare:prepare(args.data)
    else:fit(args.data,args.out)
