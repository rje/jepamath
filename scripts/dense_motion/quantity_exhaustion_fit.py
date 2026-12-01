"""Learn to predict the visibly empty side from two starting stock readings."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ARMS=('difference','raw','shuffled')


def model(arm):
    return nn.Sequential(nn.Linear(2 if arm=='raw' else 1,32),nn.SiLU(),
                         nn.Linear(32,32),nn.SiLU(),nn.Linear(32,3))


def features(pair,arm):
    return (pair if arm=='raw' else pair[:,:1]-pair[:,1:])/5


def fit(folder,out):
    file=folder/'exhaustion.npz'
    digest=hashlib.sha256(file.read_bytes()).hexdigest()
    if digest!=Path(__file__).with_name('exhaustion-source.sha256').read_text().strip():
        raise ValueError('Unexpected film readings')
    out.mkdir(exist_ok=True,parents=True)
    records=[]
    with np.load(file) as z:
        target=torch.tensor(z['terminal'],device='cuda')
        groups=[torch.where(target==i)[0] for i in range(3)]
        for seed in (0,1):
            x=torch.tensor(z['views'][:,seed],device='cuda')
            for ai,arm in enumerate(ARMS):
                torch.manual_seed(seed)
                net=model(arm).cuda();opt=torch.optim.Adam(net.parameters(),lr=.001)
                sample=torch.Generator(device='cuda').manual_seed(936+seed)
                shuffle=torch.Generator(device='cuda').manual_seed(1936+seed)
                values=features(x,arm)
                for step in range(1,1501):
                    indices=torch.cat([g[torch.randint(len(g),(32,),generator=sample,device='cuda')] for g in groups])
                    y=target[indices]
                    if arm=='shuffled':y=y[torch.randperm(len(y),generator=shuffle,device='cuda')]
                    loss=F.cross_entropy(net(values[indices]),y)
                    opt.zero_grad(set_to_none=True);loss.backward();opt.step()
                    if step%500==0:
                        if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
                        print('operator_step',(3*seed+ai)*1500+step,flush=True)
                with torch.no_grad():
                    good=net(values).argmax(1)==target
                    records.append(dict(seed=seed,arm=arm,accuracy=good.float().mean().item(),by_class=[good[g].float().mean().item() for g in groups]))
                torch.save(net.cpu().state_dict(),out/f'{seed}-{arm}.pt')
    (out/'fit.json').write_text(json.dumps(dict(rows=records,sha256=digest),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('path',type=Path);p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    fit(args.path,args.out)
