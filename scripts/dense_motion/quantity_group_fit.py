"""Learn common group membership from observed co-removals of two moving pieces."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def network():
    return nn.Sequential(nn.Linear(20,32),nn.SiLU(),nn.Linear(32,32),nn.SiLU(),nn.Linear(32,1))


def logits(net,paths):
    v=paths.flatten(2)/5
    return (net(v.flatten(1))+net(v.flip(1).flatten(1))).flatten()/2


def fit(source,out):
    file=source/'pairs.npz'
    digest=hashlib.sha256(file.read_bytes()).hexdigest()
    assert digest==Path(__file__).with_name('group-pairs.sha256').read_text().strip()
    out.mkdir(exist_ok=True,parents=True);torch.set_num_threads(1);dev=torch.device('cuda')
    logs=[]
    with np.load(file) as z:
        for seed in (0,1):
            x=torch.tensor(z[f'x{seed}'],device=dev);labels=z[f'y{seed}'];episodes=z[f'episode{seed}']
            for a,arm in enumerate(('observed','shuffled')):
                y=labels.copy();rg=np.random.default_rng(802+seed)
                if a:
                    for ep in np.unique(episodes):
                        mask=episodes==ep;y[mask]=rg.permutation(y[mask])
                pools=[torch.tensor(np.flatnonzero(y==j),device=dev) for j in (0,1)]
                target=torch.arange(2,device=dev,dtype=torch.float).repeat_interleave(64)
                torch.manual_seed(802+seed);net=network().to(dev);opt=torch.optim.Adam(net.parameters(),lr=.001)
                rng=torch.Generator(device=dev).manual_seed(1802+seed)
                for step in range(1,3001):
                    batch=torch.cat([p[torch.randint(len(p),(64,),device=dev,generator=rng)] for p in pools])
                    loss=F.binary_cross_entropy_with_logits(logits(net,x[batch]),target)
                    opt.zero_grad(set_to_none=True);loss.backward();opt.step()
                    if step%500==0:
                        assert torch.isfinite(loss)
                        print('operator_step',(2*seed+a)*3000+step,flush=True)
                with torch.inference_mode():
                    score=logits(net,x).cpu().numpy()>=0
                logs.append(dict(seed=seed,arm=arm,balanced_source_accuracy=float(np.mean([(score[y==j]==j).mean() for j in (0,1)]))))
                torch.save(net.cpu().state_dict(),out/f'{seed}-{arm}.pt')
    (out/'fit.json').write_text(json.dumps(dict(sha256=digest,rows=logs),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('data',type=Path);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();fit(a.data,a.out)
