"""Learn equality of observed quantities by matching a physically conserved stock across views."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

SIZES=(1,2,3,4,5,8)


def model(arm):
    return nn.Sequential(nn.Linear(2 if arm=='raw' else 1,32),nn.SiLU(),nn.Linear(32,32),nn.SiLU(),nn.Linear(32,1))


def values(net,arm,a,b):
    a,b=torch.broadcast_tensors(a,b)
    inputs=torch.stack((a,b),-1) if arm=='raw' else (a-b).unsqueeze(-1)
    return net(inputs/5).squeeze(-1)


@torch.inference_mode()
def scene_item(args):
    from dense_motion.quantity_product_source import PALETTES,movie,observe
    home,c,k=args
    torch.set_num_threads(1)
    rng=np.random.default_rng([918,c,k]);blank=np.full((128,128,3),PALETTES[c][0],dtype='u1')
    obs=np.full((2,2,len(SIZES)),-1);changed=[];clips={}
    for i,n in enumerate(SIZES):
        seq=movie(rng,2,c,blank,remove_index=0)[1] if n==1 else movie(rng,n,c,blank)
        seq=np.asarray(seq);changed.append(bool(np.any(seq[0]!=seq[-1])))
        for s in (0,1):
            obs[s,:,i]=[observe(home,seq[t:t+1],blank,s) for t in (0,len(seq)-1)]
        if k==0:clips[f'stock{n}']=seq
    if clips:np.savez_compressed(home/'quantity-conserved-match'/f'{c}-samples.npz',**clips)
    return obs,changed


def stage(home):
    from concurrent.futures import ProcessPoolExecutor
    root=home/'quantity-conserved-match';dest=root/'upload';dest.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(4) as pool:
        rows=list(pool.map(scene_item,[(home,c,k) for c in range(4) for k in range(8)]))
    obs,changed=map(np.array,zip(*rows))
    rng=np.random.default_rng(918)
    starts=[];ends=[];links=[]
    for row in obs:
        i,j=(rng.permutation(len(SIZES)) for _ in range(2))
        starts.append(row[:,0][:,i]);ends.append(row[:,1][:,j]);links.append(np.argsort(j)[i])
    path=dest/'stocks.npz'
    np.savez_compressed(path,starts=np.asarray(starts,dtype='f'),ends=np.asarray(ends,dtype='f'),links=links)
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    accuracy=(obs==SIZES).mean((0,2,3))
    d=dict(qualified=bool(accuracy.min()>=.95 and changed.all() and (obs>0).all()),read=accuracy.tolist(),
           changed=float(changed.mean()),sha256=digest,teaching=SIZES,withheld=[6,7,9,10],layouts=32)
    (root/'preflight.json').write_text(json.dumps(d,indent=2))
    print(d)


def fit(folder,out):
    path=folder/'stocks.npz';digest=hashlib.sha256(path.read_bytes()).hexdigest()
    if digest!=Path(__file__).with_name('quantity-conserved.sha256').read_text().strip():raise ValueError('Wrong physical stocks')
    out.mkdir(exist_ok=True,parents=True);logs=[]
    with np.load(path) as z:
        for s in (0,1):
            x=torch.tensor(z['starts'][:,s],device='cuda')
            y=torch.tensor(z['ends'][:,s],device='cuda')
            correspondence=torch.tensor(z['links'],device='cuda')
            for idx,arm in enumerate(('difference','raw','shuffled')):
                torch.manual_seed(s);net=model(arm).cuda();opt=torch.optim.Adam(net.parameters(),lr=.001)
                sample=torch.Generator(device='cuda').manual_seed(918+s)
                shuffle=torch.Generator(device='cuda').manual_seed(1918+s)
                for t in range(1,1501):
                    ix=torch.randint(len(x),(16,),device='cuda',generator=sample)
                    score=values(net,arm,x[ix,:,None],y[ix,None,:])
                    labels=correspondence[ix]
                    if arm=='shuffled':labels=torch.rand(labels.shape,generator=shuffle,device='cuda').argsort(1)
                    loss=.5*(F.cross_entropy(score.flatten(0,1),labels.flatten())+
                             F.cross_entropy(score.transpose(1,2).reshape(-1,6),labels.argsort(1).flatten()))
                    opt.zero_grad(set_to_none=True);loss.backward();opt.step()
                    if t%500==0:
                        if not torch.isfinite(loss):raise ValueError('Nonfinite match loss')
                        print('operator_step',(3*s+idx)*1500+t,flush=True)
                with torch.no_grad():
                    pick=values(net,arm,x[:,:,None],y[:,None,:]).argmax(-1)
                    acc=(pick==correspondence).float().mean().item()
                logs.append(dict(seed=s,arm=arm,physical_match=acc))
                torch.save(net.cpu().state_dict(),out/f'{s}-{arm}.pt')
    (out/'fit.json').write_text(json.dumps(dict(rows=logs,sha256=digest),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('path',type=Path);p.add_argument('--out',type=Path);args=p.parse_args()
    if args.out:fit(args.path,args.out)
    else:stage(args.path.resolve())
