"""Train one scalar balance and join map per four-film panel with matched initializations."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from dense_motion.quantity_balance_fit import encoder,code


def load(folder,name,lock):
    path=folder/name
    assert hashlib.sha256(path.read_bytes()).hexdigest()==Path(__file__).with_name(lock).read_text().strip()
    with np.load(path) as z:return dict(z)


def conserved(data,seed):
    s=seed%2
    x,y=[torch.as_tensor(data[k][:,:,s],device='cuda') for k in ('start','end')]
    target=torch.as_tensor(data['links'][:,0],device='cuda')
    torch.manual_seed(seed);net=encoder('affine').cuda()
    opt=torch.optim.Adam(net.parameters(),lr=.003)
    stream=torch.randint(len(x),(1500,16),generator=torch.Generator().manual_seed(50100+seed*2)).cuda()
    for i in stream:
        a,b=code(net,x[i]),code(net,y[i]);sd=b.std(1,unbiased=False).clamp_min(1e-5)
        err=((a[:,:,None]-b[:,None,:])/sd[:,None,None]).square();logits=-err/.1;t=target[i]
        loss=.5*(F.cross_entropy(logits.flatten(0,1),t.flatten())+
            F.cross_entropy(logits.transpose(1,2).reshape(-1,len(t[0])),t.argsort(1).flatten()))+err.gather(2,t[:,:,None]).mean()
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    return np.tile(net.weight.detach().cpu().numpy(),(24,1))


def direct(pair,end,seed,rich):
    torch.manual_seed(seed);net=encoder('affine');comp=torch.nn.Linear(2,1)
    def parameter(value):return torch.nn.Parameter(value.detach().reshape(1,-1).repeat(24,1).cuda())
    w,p,b=parameter(net.weight),parameter(comp.weight),parameter(comp.bias)
    x=torch.tensor(pair,device='cuda')/5;y=torch.tensor(end,device='cuda')/5
    opt=torch.optim.Adam([w,p,b],lr=.003);rng=torch.Generator(device='cuda').manual_seed(50101+seed*2)
    for step in range(3000):
        if rich:
            ix=torch.randint(x.shape[1],(592,),device='cuda',generator=rng)
            xx,yy=x[:,ix],y[:,ix]
        else:xx,yy=x,y
        u=(xx*w[:,None,None,:]).sum(-1);v=(yy*w[:,None,:]).sum(-1)
        residual=(u*p[:,None,:]).sum(-1)+b-v
        per_panel=residual.square().mean(1)/v.var(1,unbiased=False).clamp_min(1e-8)
        opt.zero_grad(set_to_none=True);per_panel.sum().backward();opt.step()
        if (step+1)%500==0:
            print('operator_step',seed*7500+(4500 if rich else 1500)+step+1,flush=True)
    return w.detach().cpu().numpy()


def calibrate(pair,end,weights):
    coefs=[];ranks=[];residual=[]
    for x,y,w in zip(pair,end,weights):
        scale=w.astype('d')/5
        design=np.column_stack([x@scale,np.ones(len(x))]);target=y@scale
        coef,_,rank,_=np.linalg.lstsq(design,target,rcond=None)
        coefs.append(coef);ranks.append(int(rank));residual.append(float(np.mean((design@coef-target)**2)))
    return coefs,ranks,residual


def fit(folder,out):
    data=load(folder,'laws.npz','worlds-source.sha256')
    lesson=load(folder,'joins.npz','four-join-source.sha256')
    assert np.all(data['origin']==0)
    out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for seed in range(4):
        s=seed%2
        pair=lesson['small_pair'][:,:,s];end=lesson['small_combined'][:,:,s]
        for arm in ('conservation','direct_four','direct_extra'):
            if arm=='direct_extra':
                px=lesson['extra_pair'][:,s];py=lesson['extra_combined'][:,s]
                pair=np.concatenate([pair,np.broadcast_to(px,(24,*px.shape))],axis=1)
                end=np.concatenate([end,np.broadcast_to(py,(24,*py.shape))],axis=1)
            if arm=='conservation':
                weights=conserved(data,seed);print('operator_step',seed*7500+1500,flush=True)
            else:weights=direct(pair,end,seed,arm=='direct_extra')
            coefs,ranks,residual=calibrate(pair,end,weights)
            if not np.isfinite(coefs).all():raise ValueError('nonfinite calibration')
            rows.append(dict(seed=seed,arm=arm,weights=weights.tolist(),coef=np.array(coefs).tolist(),rank=ranks,
                             training_residual=residual,unique_joins=pair.shape[1]))
    (out/'fit.json').write_text(json.dumps(dict(rows=rows),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    fit(a.folder,a.out)
