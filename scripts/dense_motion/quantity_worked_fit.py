"""Learn to use a worked operation example from reversible visual union lessons."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn


def network():
    return nn.Sequential(nn.Linear(5,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),nn.Linear(64,1))


def reorder(triples, reverse, exchange):
    left,right,total=triples.unbind(1)
    part=torch.where(exchange,right,left)
    rest=torch.where(exchange,left,right)
    return torch.stack([torch.where(reverse,total,left),torch.where(reverse,part,right),
                        torch.where(reverse,rest,total)],dim=1)


def fit(source,out):
    torch.set_num_threads(1)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    digest=hashlib.sha256(source.read_bytes()).hexdigest()
    if digest!=Path(__file__).with_name('binary-triples.sha256').read_text().strip():
        raise ValueError('Visual bundle differs from registered training set')
    with np.load(source) as z:rows=z['triples']
    assert rows.shape==(144,2,3)
    out.mkdir(parents=True,exist_ok=True)
    summary=[]
    for seed in range(2):
        raw=torch.tensor(rows[:,seed],device=device,dtype=torch.float32)
        mean=raw.mean();std=raw.std(unbiased=False)
        values=(raw-mean)/std
        for arm in range(2):
            torch.manual_seed(410+seed);net=network().to(device)
            opt=torch.optim.Adam(net.parameters(),lr=.001)
            rng=torch.Generator(device=device).manual_seed(770+seed)
            for step in range(1,10001):
                draw=torch.randint(0,36,(256,2),device=device,generator=rng)
                cells=torch.randint(0,4,(256,),device=device,generator=rng)
                other=(cells+torch.randint(1,4,(256,),device=device,generator=rng))%4
                directions=torch.randint(0,2,(256,4),device=device,generator=rng).bool()
                demo=reorder(values[36*cells+draw[:,0]],directions[:,arm],directions[:,2])
                query=reorder(values[36*other+draw[:,1]],directions[:,0],directions[:,3])
                pred=net(torch.cat([demo,query[:,:2]],dim=1)).squeeze(-1)
                loss=(pred-query[:,2]).square().mean()
                opt.zero_grad(set_to_none=True);loss.backward();opt.step()
                if step%1000==0:
                    assert torch.isfinite(loss)
                    print('operator_step',(2*seed+arm)*10000+step,flush=True)
            torch.save(dict(net=net.cpu().state_dict(),mean=mean.item(),std=std.item()),
                       out/f'{seed}-{arm}.pt')
            summary.append(dict(seed=seed,arm=arm,final_batch_rmse=loss.sqrt().item()*std.item()))
    (out/'fit.json').write_text(json.dumps(dict(source_sha256=digest,summary=summary),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('bundle',type=Path);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();fit(a.bundle/'triples.npz',a.out)
