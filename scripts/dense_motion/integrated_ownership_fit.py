"""Retain earlier motion evidence in a learned pairwise ownership correction."""
import argparse
from functools import lru_cache
from pathlib import Path
import hashlib,json
import numpy as np
import torch
from torch import nn
from dense_motion.direction_curriculum_fit import verify
from dense_motion.shared_ownership_features import WIDTH

ARMS=('integrated','earlier_only','newer_only')
FAMILIES=('mixed_train','cylinder_train','folded658')
LOCK='integrated-ownership-lock.json'


class Correction(nn.Module):
    def __init__(self,arm):
        super().__init__()
        self.arm=arm
        self.net=nn.Sequential(nn.Linear(25+1+5*WIDTH,128),nn.GELU(),nn.Linear(128,64),nn.GELU(),nn.Linear(64,1))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
        gain=torch.ones(WIDTH);gain[1]=16.;gain[8:]=2.
        self.register_buffer('gain',gain)

    def forward(self,x,legacy,shared):
        x=x.float();legacy=legacy.float();shared=shared.float().clamp(-8.,8.)
        ref=x[:,:1];new=torch.cat((ref,(x[:,1:]-ref)*self.gain),axis=1).flatten(1)
        if self.arm=='earlier_only':
            new=torch.zeros_like(new);shared=torch.zeros_like(shared)
        if self.arm=='newer_only':
            base=shared;legacy=torch.zeros_like(legacy)
        else:base=3.*legacy[:,0]
        delta=self.net(torch.cat((legacy,shared[:,None]/4,new),axis=1)).flatten()
        return base+delta,delta


def prepare(root):
    q=json.loads((root/'source-quality.json').read_text());assert q['qualified']
    out=root/'upload';out.mkdir(exist_ok=True);stats={};checks={}
    for f in FAMILIES:
        files=sorted((root/'evidence'/f).glob('*.npz'))
        assert len(files)==q['families'][f]['admitted']
        for bank_index,bank in enumerate((612,614)):
            for s in (0,1):
                parts=[];ids=[];counts=[]
                for p in files:
                    with np.load(p) as z:
                        assert tuple(z['banks'])==(612,614)
                        yy=z['y'];seed=np.repeat(z['key'][:,-2],np.diff(z['meta'][:,0],prepend=0))
                        use=(yy>=0)&(seed==s)
                        if use.any():
                            parts.append((z['x'][use],z['legacy'][use,bank_index],z['shared'][use,bank_index],yy[use]))
                            ids.append(int(p.stem));counts.append(int(use.sum()))
                x,l,n,y=(np.concatenate(v) for v in zip(*parts,strict=True))
                assert np.isfinite(x).all() and np.isfinite(l).all() and np.isfinite(n).all()
                assert (np.abs(l[:,0])==1).all() and len(np.unique(y))==2
                dest=out/f'{f}-{bank}-{s}.npz'
                np.savez_compressed(dest,x=x,legacy=l,shared=n,y=y,ids=ids,count=counts)
                checks[dest.name]=hashlib.sha256(dest.read_bytes()).hexdigest()
                earlier=(l[:,0]>0)==y;newer=(n>0)==y
                stats[dest.name]=dict(used_layouts=len(ids),labeled_pairs=len(y),positive=int(y.sum()),
                    both_correct=int((earlier&newer).sum()),earlier_only=int((earlier&~newer).sum()),
                    newer_only=int((~earlier&newer).sum()),neither_correct=int((~earlier&~newer).sum()))
    Path(__file__).with_name(LOCK).write_text(json.dumps(checks,indent=2)+'\n')
    (root/'exposure.json').write_text(json.dumps(stats,indent=2)+'\n')


def fit(data,out):
    verify(data,LOCK);out.mkdir(exist_ok=True,parents=True)
    for b,bank in enumerate((612,614)):
        for s in (0,1):
            rows=[];spans=[];offset=0
            for f in FAMILIES:
                with np.load(data/f'{f}-{bank}-{s}.npz') as z:
                    rows.append(tuple(torch.from_numpy(z[k]).cuda() for k in ('x','legacy','shared','y')))
                    count=z['count'];spans.append((offset+np.cumsum(count)-count,count));offset+=int(count.sum())
            x,legacy,shared,y=(torch.cat(v) for v in zip(*rows,strict=True));del rows
            for a,arm in enumerate(ARMS):
                dest=out/f'{bank}-{s}-{arm}.pt'
                if dest.exists():continue
                torch.manual_seed(65400+s);rng=np.random.default_rng(65410+s)
                model=Correction(arm).cuda();optim=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
                for step in range(1,5001):
                    u=rng.random((2,3,32));sample=[]
                    for j,(start,count) in enumerate(spans):
                        slot=(u[0,j]*len(count)).astype(int)
                        sample.append(start[slot]+(u[1,j]*count[slot]).astype(int))
                    ix=torch.from_numpy(np.concatenate(sample)).cuda()
                    logits,delta=model(x[ix],legacy[ix],shared[ix])
                    loss=nn.functional.binary_cross_entropy_with_logits(logits,y[ix].float())+.01*delta.abs().mean()
                    optim.zero_grad(set_to_none=True);loss.backward();optim.step()
                    if step%500==0:
                        assert torch.isfinite(loss)
                        print('integrated_step',((b*2+s)*3+a)*5000+step,bank,s,arm,step,float(loss.detach()),flush=True)
                tmp=dest.with_suffix('.tmp');torch.save(model.cpu().state_dict(),tmp);tmp.replace(dest)


@lru_cache(maxsize=32)
def fitted(root,bank,seed,arm):
    net=Correction(arm)
    net.load_state_dict(torch.load(root/'results'/f'{bank}-{seed}-{arm}.pt',weights_only=True,map_location='cpu'))
    return net.eval()


@torch.inference_mode()
def predict_logits(root,banks,seed,arm,x,legacy,shared):
    xx=torch.from_numpy(x);logits=[]
    for i,b in enumerate(banks):
        v,_=fitted(root,b,seed,arm)(xx,torch.from_numpy(legacy[:,i]),torch.from_numpy(shared[:,i]))
        logits.append(v.numpy())
    return np.mean(logits,axis=0)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('data',type=Path);p.add_argument('out',type=Path,nargs='?')
    p.add_argument('--prepare',action='store_true');a=p.parse_args()
    if a.prepare:prepare(a.data)
    else:fit(a.data,a.out)
