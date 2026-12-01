"""Compare conservation and composition lesson order with matched initialization and exposure."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from dense_motion.quantity_balance_fit import code,encoder

ARMS=('staged','interleaved','reverse','join_only')


def lesson(arm,step):
    if arm=='staged':return step<1500
    if arm=='interleaved':return step%2==0
    if arm=='reverse':return step>=1500
    return False


def fit(folder,out):
    path=folder/'laws.npz'
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest==Path(__file__).with_name('worlds-source.sha256').read_text().strip()
    out.mkdir(parents=True,exist_ok=True);log=[]
    with np.load(path) as data:
        for seed in range(4):
            s=seed%2
            def device(key):return torch.as_tensor(data[key],device='cuda')
            x,y,pair,end,origin=(device(k).select(axis,s) for k,axis in [('start',2),('end',2),('pair',2),('combined',2),('origin',1)])
            links=device('links')[:,0]
            streams=[torch.randint(len(x),(3000,16),generator=torch.Generator().manual_seed(50100+seed*2+j)).cuda() for j in range(2)]
            for a,arm in enumerate(ARMS):
                torch.manual_seed(seed);net=encoder('affine').cuda();op=torch.nn.Linear(2,1).cuda()
                opt=torch.optim.Adam([*net.parameters(),*op.parameters()],lr=.003)
                seen=[0,0]
                for step in range(3000):
                    conserve=lesson(arm,step);idx=int(not conserve);i=streams[idx][seen[idx]];seen[idx]+=1
                    if conserve:
                        lx,ly=code(net,x[i]),code(net,y[i])
                        err=((lx[:,:,None]-ly[:,None,:])/ly.std(1,unbiased=False).clamp_min(1e-5)[:,None,None]).square()
                        logits=-err/.10;target=links[i]
                        loss=.5*(F.cross_entropy(logits.flatten(0,1),target.flatten())+
                            F.cross_entropy(logits.transpose(1,2).reshape(-1,x.shape[1]),target.argsort(1).flatten()))+err.gather(2,target[:,:,None]).mean()
                    else:
                        zero=code(net,origin[i])
                        u=code(net,pair[i])-zero[:,None,None];v=code(net,end[i])-zero[:,None]
                        pred=op(u).squeeze(-1)
                        loss=(pred-v).square().mean()/v.var(unbiased=False).clamp_min(1e-8)
                    opt.zero_grad(set_to_none=True);loss.backward();opt.step()
                    if (step+1)%500==0:
                        if not torch.isfinite(loss):raise ValueError('nonfinite lesson objective')
                        print('operator_step',(seed*len(ARMS)+a)*3000+step+1,flush=True)
                with torch.no_grad():
                    zero=code(net,origin);u=code(net,pair)-zero[:,None,None];v=code(net,end)-zero[:,None]
                    design=torch.cat([u,torch.ones_like(u[:,:,:1])],dim=2).reshape(-1,3)
                    coef=torch.linalg.lstsq(design.double(),v.reshape(-1,1).double()).solution[:,0].float()
                    torch.save(dict(net=net.cpu().state_dict(),coef=coef.cpu()),out/f'{seed}-{arm}.pt')
                    log.append(dict(seed=seed,reader=s,arm=arm,association_updates=seen[0],join_updates=seen[1],
                                    weights=net.weight.flatten().tolist(),final_op=coef.tolist(),
                                    online_op=op.weight.flatten().tolist(),online_intercept=op.bias.item()))
    (out/'fit.json').write_text(json.dumps(dict(sha256=digest,rows=log),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();fit(a.folder,a.out)
