"""Fit a free signed coordinate by cancellation correspondence and an affine join by observation."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ARMS=('affine','nonlinear','shuffled','initialized')


def encoder(arm):
    return nn.Sequential(nn.Linear(2,32),nn.SiLU(),nn.Linear(32,1)) if arm=='nonlinear' else nn.Linear(2,1)


def code(net,x):return net(x/5).squeeze(-1)


def fit(folder,out,worlds=False):
    p=folder/('laws.npz' if worlds else 'conservation.npz');digest=hashlib.sha256(p.read_bytes()).hexdigest()
    if digest!=Path(__file__).with_name('worlds-source.sha256' if worlds else 'balance-source.sha256').read_text().strip():raise ValueError('Wrong balance bank')
    out.mkdir(exist_ok=True,parents=True);log=[]
    with np.load(p) as z:
        for s in (0,1):
            x,y=[torch.tensor(z[k][:,:,s],device='cuda') for k in ('start','end')]
            target=torch.tensor(z['links'],device='cuda');origin=torch.tensor(z['origin'][:,s],device='cuda')
            pair=torch.tensor(z['pair'][:,:,s],device='cuda')
            observed=torch.tensor(z['combined'][:,:,s],device='cuda')
            arms=('pairing','transfer','unpaired') if worlds else ARMS
            for n,arm in enumerate(arms):
                torch.manual_seed(s);net=encoder(arm).cuda();opt=torch.optim.Adam(net.parameters(),lr=.003)
                sample=torch.Generator(device='cuda').manual_seed(950+s)
                noise=torch.Generator(device='cuda').manual_seed(1950+s)
                if arm!='initialized':
                    for step in range(1,1501):
                        i=torch.randint(len(x),(16,),device='cuda',generator=sample)
                        lx,ly=code(net,x[i]),code(net,y[i])
                        scale=ly.std(1,unbiased=False).clamp_min(1e-5)
                        err=((lx[:,:,None]-ly[:,None,:])/scale[:,None,None]).square()
                        logits=-err/.10
                        if arm in ('shuffled','unpaired'):
                            labels=torch.rand((16,x.shape[1]),device='cuda',generator=noise).argsort(1)
                        else:labels=target[i,int(arm=='transfer')] if worlds else target[i]
                        loss=.5*(F.cross_entropy(logits.flatten(0,1),labels.flatten())+
                            F.cross_entropy(logits.transpose(1,2).reshape(-1,x.shape[1]),labels.argsort(1).flatten()))+err.gather(2,labels[:,:,None]).mean()
                        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
                        if step%500==0:
                            if not torch.isfinite(loss):raise ValueError('Nonfinite conservation loss')
                            print('operator_step',(3*s+n)*1500+step,flush=True)
                with torch.no_grad():
                    neutral=code(net,origin)
                    u=code(net,pair)-neutral[:,None,None];v=code(net,observed)-neutral[:,None]
                    design=torch.cat((u,torch.ones_like(u[:,:,:1])),dim=2).reshape(-1,3)
                    coef=torch.linalg.lstsq(design.double(),v.reshape(-1,1).double()).solution[:,0].float()
                    dist=abs(code(net,x)[:,:,None]-code(net,y)[:,None])
                    if worlds:
                        paired_scores=[(dist.argmin(2)==target[:,j]).float().mean().item() for j in (0,1)]
                        fit_accuracy=paired_scores
                    else:fit_accuracy=(dist.argmin(2)==target).float().mean().item()
                torch.save(dict(net=net.cpu().state_dict(),coef=coef.cpu()),out/f'{s}-{arm}.pt')
                row=dict(seed=s,arm=arm,source_match=fit_accuracy,composition=coef.tolist())
                if arm!='nonlinear':row['input_weights']=net.weight.detach().numpy().flatten().tolist()
                log.append(row)
    (out/'fit.json').write_text(json.dumps(dict(sha256=digest,rows=log),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('path',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--worlds',action='store_true');args=p.parse_args()
    fit(args.path,args.out,args.worlds)
