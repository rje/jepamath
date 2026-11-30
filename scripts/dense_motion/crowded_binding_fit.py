"""Match target evidence and context in four pair-binding fits per visual seed."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import torch
from torch import nn

ARMS=('pair_future','context_future','pair_shuffled','context_shuffled')


def model():
    return nn.Sequential(nn.Flatten(),nn.Linear(108,96),nn.SiLU(),nn.Linear(96,48),nn.SiLU(),nn.Linear(48,1))


def read(root,seed):
    data={}
    for c in range(4):
        with np.load(root/f'{c}-{seed}.npz') as z:
            for k in z:
                data.setdefault(k,[]).append(z[k])
    return {k:np.concatenate(v) for k,v in data.items()}


def permutation(x,a,b):
    ends=torch.where(a[:,None,None,None],x[:,:,[1,0]],x[:,:,:2])
    others=torch.where(b[:,None,None,None],x[:,:,[3,2]],x[:,:,2:])
    return torch.cat((ends,others),dim=2)


def input_arm(x,arm):
    if arm.startswith('context'):
        return x
    z=x.clone()
    z[:,:,2:]=0
    return z


def train(root,out):
    lock=json.loads(Path(__file__).with_name('crowded-binding-lock.json').read_text())
    assert all(hashlib.sha256((root/f).read_bytes()).hexdigest()==v for f,v in lock.items())
    out.mkdir(exist_ok=True,parents=True)
    for s in (0,1):
        z=read(root,s)
        assert len(set(z['ids']))==len(z['ids'])==96 and np.all(z['ids']//1000000==409)
        valid=np.isfinite(z['y'])
        assert valid.mean()>=.90
        keys=z['key'][valid]
        true=z['y'][valid]
        shuffled=true.copy()
        sg=np.random.default_rng(409716+s)
        for ident in z['ids']:
            for d in (0,1):
                mask=(keys[:,0]==ident)&(keys[:,1]==d)
                shuffled[mask]=sg.permutation(true[mask])
        allx=torch.from_numpy(z['x'][valid]).cuda()
        for j,arm in enumerate(ARMS):
            torch.manual_seed(409732+s)
            rng=np.random.default_rng(409827+s)
            net=model().cuda();opt=torch.optim.AdamW(net.parameters(),lr=.0015)
            target=torch.tensor(shuffled if arm.endswith('shuffled') else true,dtype=torch.float32,device='cuda')
            x=input_arm(allx,arm)
            for t in range(1,2001):
                ix=rng.integers(len(x),size=128)
                a,b=torch.from_numpy(rng.random((2,128))<.5).cuda()
                logits=net(permutation(x[ix],a,b)).flatten()
                loss=nn.functional.binary_cross_entropy_with_logits(logits,target[ix])
                opt.zero_grad(set_to_none=True);loss.backward();opt.step()
                if t%200==0:print('binding_step',s*8000+j*2000+t,s,arm,float(loss.detach()),flush=True)
            assert torch.isfinite(loss)
            torch.save(net.cpu().state_dict(),out/f'{s}-{arm}.pt')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();train(a.root,a.out)
