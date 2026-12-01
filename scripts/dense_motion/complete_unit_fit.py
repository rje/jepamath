"""Match every layout draw while changing only the loss on fully observable scenes."""
from functools import lru_cache
from pathlib import Path
import argparse
import numpy as np
import torch
from dense_motion.direction_curriculum_fit import verify
from dense_motion.integrated_ownership_fit import Correction,FAMILIES,LOCK

ARMS=('hardest','mean')


def sources(data,index,bank,s,device="cuda"):
    tensors=[];specs=[]
    for f in FAMILIES:
        with np.load(index/f'{f}-{s}.npz') as m,np.load(data/f'{f}-{bank}-{s}.npz') as z:
            np.testing.assert_array_equal(z['ids'],m['ids'])
            ids=m['index'];count=m['count'];layout=m['layout'];clean=m['clean']
            np.testing.assert_array_equal(np.sort(ids),np.arange(len(z['y'])))
            tensors.append(tuple(torch.from_numpy(z[k][ids]).to(device) for k in ('x','legacy','shared','y')))
            specs.append((np.cumsum(count)-count,count,clean,[np.flatnonzero(layout==j) for j in range(len(z['ids']))]))
    return tensors,specs


def fit(data,index,out):
    verify(data,LOCK);verify(index,'complete-unit-lock.json');out.mkdir(parents=True,exist_ok=True)
    for bi,b in enumerate((612,614)):
        for s in (0,1):
            tensors,specs=sources(data,index,b,s)
            for a,arm in enumerate(ARMS):
                path=out/f'{b}-{s}-{arm}.pt'
                if path.exists():continue
                torch.manual_seed(65400+s);rng=np.random.default_rng(67010+s)
                net=Correction('integrated').cuda();opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
                for step in range(1,3001):
                    inputs=[];clean=[];sizes=[]
                    for (start,count,full,layouts),family in zip(specs,tensors,strict=True):
                        choices=layouts[rng.integers(len(layouts))];i=int(choices[rng.integers(len(choices))])
                        piece=slice(start[i],start[i]+count[i]);inputs.append(tuple(v[piece] for v in family))
                        clean.append(bool(full[i]));sizes.append(int(count[i]))
                    x,l,n,y=(torch.cat(col) for col in zip(*inputs,strict=True));v,shift=net(x,l,n)
                    errors=torch.nn.functional.binary_cross_entropy_with_logits(v,y.float(),reduction='none')
                    losses=[]
                    for e,d,admitted in zip(errors.split(sizes),shift.split(sizes),clean,strict=True):
                        local=e.mean()
                        if arm=='hardest' and admitted:local=(local+e.max())*.5
                        losses.append(local+.01*d.abs().mean())
                    loss=torch.stack(losses).mean();opt.zero_grad(set_to_none=True);loss.backward();opt.step()
                    if step%300==0:
                        assert torch.isfinite(loss)
                        print('unit_step',((bi*2+s)*2+a)*3000+step,b,s,arm,step,float(loss.detach()),flush=True)
                tmp=path.with_suffix('.tmp');torch.save(net.cpu().state_dict(),tmp);tmp.replace(path)


@lru_cache(maxsize=16)
def fitted(root,bank,seed,arm):
    net=Correction('integrated')
    net.load_state_dict(torch.load(root/'results'/f'{bank}-{seed}-{arm}.pt',weights_only=True,map_location='cpu'))
    return net.eval()


@torch.inference_mode()
def predict_logits(root,banks,seed,arm,x,legacy,shared):
    out=[]
    xx=torch.from_numpy(x)
    for i,bank in enumerate(banks):
        v,_=fitted(root,bank,seed,arm)(xx,torch.from_numpy(legacy[:,i]),torch.from_numpy(shared[:,i]))
        out.append(v.numpy())
    return np.mean(out,axis=0)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('data','index','out'):p.add_argument(name,type=Path)
    a=p.parse_args();fit(a.data,a.index,a.out)
