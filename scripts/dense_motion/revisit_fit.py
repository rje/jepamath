"""Fit a first/latest spatial gate to future visual targets from matched curricula."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from dense_motion.glimpse_fit import STOCKS, read_inputs


def features(views, mask=None):
    xy=views[...,1:]
    if mask is None:
        mask=np.ones(views.shape[:2],dtype=bool)
    dist=np.linalg.norm(xy[:,:,None]-xy[:,None],axis=-1)
    length=dist.shape[-1]
    before=np.tril(np.ones((length,length),dtype=bool),-1)
    pair=mask[:,None,:] & mask[:,:,None]
    def near(direction):
        return np.min(np.where(direction & pair,dist,np.inf),axis=-1)
    return np.stack([views[:,:,0]*mask,near(before),near(before.T)],axis=-1)


def predict(p,x,mixture):
    d=x[...,1:]
    fixed=d.isinf()
    gate=torch.sigmoid(p[0]*d.masked_fill(fixed,0)+p[1]).masked_fill(fixed,1.)
    values=(gate*x[:,:,:1]).sum(1)
    if mixture=='learn':
        a=p[4].sigmoid()
        integrated=values[:,0]*(1-a)+values[:,1]*a
    else:
        integrated=values[:,0 if mixture=='first' else 1]
    return p[2]*integrated+p[3]


def make_bank(root,s):
    inp,y,ids=read_inputs(root,s)
    assert len(set(ids))==96 and np.all((ids>=386000000)&(ids<387000000))
    layout,stock,rep=np.indices((96,8,48)).reshape(3,-1)
    rng=np.random.default_rng(389308)
    n=len(layout)
    length=rng.integers(3,8,n)
    mask=np.arange(7)<length[:,None]
    loc=rng.integers(3,size=(n,7))
    loc[:,:3]=np.arange(3)
    loc=np.take_along_axis(loc,np.argsort(np.where(mask,rng.random(loc.shape),2),axis=-1),axis=1)
    quantity=STOCKS[stock[:,None],loc]
    changed=quantity.copy()
    revisited=(loc[:,:,None]==loc[:,None,:]) & np.triu(np.ones((7,7),dtype=bool),1) & mask[:,None,:]
    earlier=revisited.any(-1)
    flip=earlier.any(1) & (rng.random(n)<.5)
    idx=np.argmax(np.where(earlier,rng.random(loc.shape),-1),axis=1)
    changed[np.flatnonzero(flip),idx[flip]] ^= 1
    examples=[features(inp[layout[:,None],2*loc+q],mask) for q in [quantity,changed]]
    return examples, y[layout,stock], int(flip.sum())


def run(root,out):
    out.mkdir(exist_ok=True,parents=True)
    lock=json.loads(Path(__file__).with_name('glimpse-lock.json').read_text())
    assert all(hashlib.sha256((root/k).read_bytes()).hexdigest()==sha for k,sha in lock.items())
    diags={}
    params={}
    for s in (0,1):
        xx,yy,nchange=make_bank(root,s)
        y=torch.tensor(yy,device='cuda',dtype=torch.float64)
        for i,(arm,mix) in enumerate([('first','first'),('stationary','learn'),('supplement','learn')]):
            x=torch.tensor(xx[int(arm=='supplement')],device='cuda',dtype=torch.float64)
            p=torch.tensor([0.,0.,1.,0.]+([0.] if mix=='learn' else []),device='cuda',dtype=torch.float64,requires_grad=True)
            opt=torch.optim.LBFGS([p],max_iter=180,max_eval=240,tolerance_grad=1e-9,tolerance_change=1e-12,line_search_fn='strong_wolfe')
            def closure():
                opt.zero_grad()
                loss=torch.nn.functional.smooth_l1_loss(predict(p,x,mix),y,beta=.5)
                loss.backward()
                return loss
            before=closure().item()
            opt.step(closure)
            after=closure().item()
            key=f'{s}_{arm}'
            params[key]=p.detach().cpu().numpy()
            state=opt.state[p]
            diags[key]=dict(initial=before,final=after,iterations=state['n_iter'],calls=state['func_evals'],grad_inf=float(p.grad.abs().max()),parameters=params[key].tolist(),changed=nchange if arm=='supplement' else 0)
            print('gate_step',s*3+i+1,diags[key],flush=True)
    np.savez(out/'weights.npz',**params)
    (out/'fit.json').write_text(json.dumps(diags,indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    run(a.root,a.out)
