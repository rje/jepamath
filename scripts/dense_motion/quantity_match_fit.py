"""Compare proper and shuffled visual correspondence using the frozen inferred groups."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from set_comparison.network import Comparator, symmetric_loss

ARMS=('initial','shuffled','proper')


def pack(folder):
    records=[]
    paths=sorted((folder/'groups').glob('*.npz'))
    ids=np.asarray([int(p.stem) for p in paths])
    for p in paths:
        with np.load(p) as z:
            sizes=z['sizes'];features=z['features']
        offsets=np.cumsum(sizes.ravel())[:-1]
        rows=np.split(features,offsets)
        assert len(rows)==32 and len(features)==sizes.sum()
        records.append((sizes,rows))
    max_objects=max(s.max() for s,_ in records)
    x=np.zeros((len(paths),8,2,2,max_objects,384),np.float16)
    mask=np.zeros(x.shape[:-1],bool)
    for layout,(_,rows) in enumerate(records):
        for i,row in enumerate(rows):
            k,s,d=np.unravel_index(i,(8,2,2));size=len(row)
            x[layout,k,s,d,:size]=row
            mask[layout,k,s,d,:size]=True
    return ids,x,mask


def prepare(root):
    ids,x,mask=pack(root)
    assert len(ids)>=96 and min(np.bincount((ids-678000000)//10000,minlength=4))>=20
    assert np.all((ids//1000000)==678) and len(set(ids))==len(ids)
    target=root/'upload';target.mkdir(exist_ok=True)
    path=target/'groups.npz'
    np.savez_compressed(path,x=x,mask=mask,ids=ids)
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    Path(__file__).with_name('quantity-match-lock.json').write_text(json.dumps({'groups.npz':digest},indent=2)+'\n')


def fit(data,out):
    path=data/'groups.npz'
    expected=json.loads(Path(__file__).with_name('quantity-match-lock.json').read_text())
    assert hashlib.sha256(path.read_bytes()).hexdigest()==expected[path.name]
    with np.load(path) as z:
        features=torch.from_numpy(z['x']).cuda().float()
        valid=torch.from_numpy(z['mask']).cuda()
    out.mkdir(parents=True,exist_ok=True)
    for seed in (0,1):
        x=features[:,:,seed];mask=valid[:,:,seed]
        rng=np.random.default_rng(67610+seed)
        layout=torch.tensor(rng.integers(len(x),size=(10000,32,1)),device='cuda')
        first=rng.integers(8,size=(10000,32));other=(first+rng.integers(1,8,size=first.shape))%8
        stock=torch.tensor(np.stack([first,other],axis=-1),device='cuda')
        random_swaps=torch.tensor(rng.integers(2,size=first.shape),device='cuda',dtype=torch.bool)
        for j,arm in enumerate(ARMS):
            path=out/f'{seed}-{arm}.pt'
            if path.exists():continue
            torch.manual_seed(218939+seed);net=Comparator('sum').cuda()
            if arm!='initial':
                opt=torch.optim.AdamW(net.parameters(),lr=.00005,weight_decay=.01)
                swaps=random_swaps if arm=='shuffled' else torch.zeros_like(random_swaps)
                for i,(lay,st,swap) in enumerate(zip(layout,stock,swaps,strict=True),1):
                    h=net(x[lay,st],mask[lay,st])
                    loss=symmetric_loss(torch.cat((h[:,:,0],h[:,:,1]),1),swap)
                    opt.zero_grad(set_to_none=True);loss.backward();opt.step()
                    if i%500==0:
                        assert torch.isfinite(loss)
                        print('quantity_step',(2*seed+j-1)*10000+i,float(loss.detach()),flush=True)
            tmp=path.with_suffix('.tmp');torch.save(net.cpu().state_dict(),tmp);tmp.replace(path)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('data',type=Path);p.add_argument('--out',type=Path)
    a=p.parse_args()
    if a.out:fit(a.data,a.out)
    else:prepare(a.data)
