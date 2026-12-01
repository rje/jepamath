"""Fit two-card predictions to measured physical outcomes."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn


def network():
    return nn.Sequential(nn.Linear(2,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),nn.Linear(64,1))


def stage(home):
    source = home/'quantity-product-832'
    report = json.loads((source/'decision.json').read_text())
    if not report['qualified']:
        return
    root = home/'quantity-product-head'
    dest = root/'upload'
    dest.mkdir(exist_ok=True,parents=True)
    with np.load(source/'source.npz') as z:
        triples, decks, ids = z['triples'], z['decks'], z['ids']
    cell = ids % 1000000 // 10000
    rng=np.random.default_rng(832)
    order=np.array([rng.permutation(10) for _ in ids])
    shuffled=decks[np.arange(len(ids))[:,None,None],np.arange(2)[None,:,None],order[:,None,:]]
    data={}; excluded=[]; kept=[]
    for seed in (0,1):
        features=[];targets=[];dropped=np.zeros((len(triples[0,seed]),3),int)
        for i,movies in enumerate(triples[:,seed]):
            choices=[j for j in range(len(ids)) if j!=i]
            for k,(a,b,total) in enumerate(movies):
                if min(a,b,total)<1:
                    dropped[k,0]+=1;continue
                if (a,b)==(3,3):
                    dropped[k,1]+=1;continue
                for _ in range(8):
                    j=rng.choice(choices)
                    h=rng.choice([t for t in choices if cell[t]!=cell[j]])
                    x=[]
                    for deck,value in ((shuffled[j,seed],a),(shuffled[h,seed],b)):
                        valid=np.where(deck>=1)[0]
                        dist=abs(deck[valid]-value)
                        x.append(deck[rng.choice(valid[dist==dist.min()])])
                    if x==[3,3]:
                        dropped[k,2]+=1;continue
                    features.append(x);targets.append(total)
        data[f'x{seed}']=np.array(features,dtype='f')
        data[f'y{seed}']=np.array(targets,dtype='f')
        excluded.append(dropped.tolist());kept.append(len(targets))
    path=dest/'lessons.npz'
    np.savez_compressed(path,**data)
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    Path(__file__).with_name('product-lessons.sha256').write_text(digest+'\n')
    (root/'preflight.json').write_text(json.dumps(dict(qualified=True,sha256=digest,rows=kept,pairs=report['pairs'],
            exclusions='invalid movies, observed held movies, bound held card draws',excluded=excluded),indent=2)+'\n')


def fit(source,out):
    path=source/'lessons.npz'
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest==Path(__file__).with_name('product-lessons.sha256').read_text().strip()
    out.mkdir(exist_ok=True,parents=True)
    logs=[]
    with np.load(path) as data:
        for seed in (0,1):
            x=torch.tensor(data[f'x{seed}'],device='cuda')
            original=torch.tensor(data[f'y{seed}'],device='cuda')
            assert not torch.any(torch.all(x==3,dim=1))
            xm,xs=x.mean(0),x.std(0);ym,ys=original.mean(),original.std()
            u=(x-xm)/xs
            for arm_id,arm in enumerate(('observed','shuffled')):
                rng=torch.Generator(device='cuda').manual_seed(1832+seed)
                y=original if arm=='observed' else original[np.random.default_rng(832+seed).permutation(len(x))]
                v=(y-ym)/ys
                torch.manual_seed(832+seed)
                net=network().cuda();opt=torch.optim.Adam(net.parameters(),lr=.001)
                for step in range(1,3001):
                    take=torch.randint(len(x),(128,),device='cuda',generator=rng)
                    loss=(net(u[take]).flatten()-v[take]).square().mean()
                    opt.zero_grad(set_to_none=True);loss.backward();opt.step()
                    if step%500==0:
                        assert torch.isfinite(loss)
                        print('operator_step',(2*seed+arm_id)*3000+step,flush=True)
                with torch.no_grad():
                    fitted=net(u).flatten()*ys+ym
                    logs.append(dict(seed=seed,arm=arm,source_rmse=float((fitted-original).square().mean().sqrt())))
                torch.save(dict(weights=net.cpu().state_dict(),xm=xm.cpu(),xs=xs.cpu(),ym=ym.cpu(),ys=ys.cpu()),out/f'{seed}-{arm}.pt')
    (out/'fit.json').write_text(json.dumps(dict(sha256=digest,rows=logs),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('path',type=Path);p.add_argument('--out',type=Path)
    a=p.parse_args()
    if a.out:fit(a.path,a.out)
    else:stage(a.path.resolve())
