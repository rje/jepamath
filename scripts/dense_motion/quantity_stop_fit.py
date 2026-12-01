"""Learn whether another group should be added from observed stops in arrival movies."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn


def network():
    return nn.Sequential(nn.Linear(2,16),nn.SiLU(),nn.Linear(16,1))


def fit(data,out):
    path=data/'stops.npz'
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest==Path(__file__).with_name('arrival-stops.sha256').read_text().strip()
    rows=[];out.mkdir(exist_ok=True,parents=True)
    with np.load(path) as z:
        for seed in (0,1):
            x=torch.tensor(z[f'x{seed}'],device='cuda')/5
            truth=z[f'y{seed}'].astype(int)
            for aid,arm in enumerate(('observed','shuffled')):
                labs=truth.copy() if aid==0 else np.random.default_rng(842+seed).permutation(truth)
                y=torch.tensor(labs,device='cuda',dtype=torch.float32)
                pool=[torch.tensor(np.flatnonzero(labs==c),device='cuda') for c in (0,1)]
                rng=torch.Generator(device='cuda').manual_seed(1842+seed)
                torch.manual_seed(seed);net=network().cuda();opt=torch.optim.Adam(net.parameters(),lr=.001)
                for step in range(1,2001):
                    idx=torch.cat([p[torch.randint(len(p),(64,),generator=rng,device='cuda')] for p in pool])
                    loss=nn.functional.binary_cross_entropy_with_logits(net(x[idx]).flatten(),y[idx])
                    opt.zero_grad(set_to_none=True);loss.backward();opt.step()
                    if step%500==0:
                        assert torch.isfinite(loss)
                        print('operator_step',(seed*2+aid)*2000+step,flush=True)
                with torch.inference_mode():
                    pred=net(x).flatten().ge(0).cpu().numpy().astype(int)
                rows.append(dict(seed=seed,arm=arm,truth_by_prediction=np.bincount(2*truth+pred,minlength=4).reshape(2,2).tolist(),
                                 fitted_label_by_prediction=np.bincount(2*labs+pred,minlength=4).reshape(2,2).tolist()))
                torch.save(net.cpu().state_dict(),out/f'{seed}-{arm}.pt')
    (out/'fit.json').write_text(json.dumps(dict(sha256=digest,rows=rows),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('data',type=Path);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();fit(a.data,a.out)
