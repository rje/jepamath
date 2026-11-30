"""Learn an intervention's later visual stock from two tracked surface regions."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import torch
from torch import nn

ARMS=('history','static','permuted')


def model():
    return nn.Sequential(nn.Flatten(),nn.Linear(45,48),nn.SiLU(),nn.Linear(48,24),nn.SiLU(),nn.Linear(24,1))


def reverse(x):
    return x[..., [2,3,0,1,4]]


def frames(x,arm):
    return x[:,:1].expand(-1,9,-1) if arm=='static' else x


def read(root,s):
    d={}
    for c in range(4):
        with np.load(root/f'{c}.npz') as z:
            for k in ('ids',f'x{s}',f'target{s}',f'common{s}'):d.setdefault(k,[]).append(z[k])
    return [np.concatenate(d[k]) for k in ('ids',f'x{s}',f'target{s}',f'common{s}')]


def run(root,out):
    out.mkdir(exist_ok=True,parents=True)
    lock=json.loads(Path(__file__).with_name('one-removal-lock.json').read_text())
    for name,expected in lock.items():assert hashlib.sha256((root/name).read_bytes()).hexdigest()==expected
    for s in (0,1):
        ids,x,y,_=read(root,s)
        assert len(set(ids))==192 and np.all(ids//1000000==398)
        x=torch.tensor(x.reshape(-1,9,5),dtype=torch.float32,device='cuda')
        flipped=y.copy()
        indices=np.random.default_rng(398119).permutation(192)[:96]
        flipped[indices]=flipped[indices,::-1]
        for ai,arm in enumerate(ARMS):
            target=torch.tensor((flipped if arm=='permuted' else y).reshape(-1),dtype=torch.float32,device='cuda')
            torch.manual_seed(398171+s);rng=np.random.default_rng(398135+s)
            net=model().cuda()
            opt=torch.optim.AdamW(net.parameters(),lr=.002)
            for t in range(1,2001):
                ix=rng.integers(len(x),size=128);swap=torch.from_numpy(rng.random(128)<.5).cuda()
                v=frames(x[ix],arm)
                pred=net(torch.where(swap[:,None,None],reverse(v),v)).flatten()
                loss=nn.functional.smooth_l1_loss(pred,target[ix],beta=.5)
                opt.zero_grad(set_to_none=True);loss.backward();opt.step()
                if t%250==0:print('removal_step',6000*s+2000*ai+t,s,arm,float(loss.detach()),flush=True)
            assert torch.isfinite(loss)
            torch.save(net.cpu().state_dict(),out/f'{s}-{arm}.pt')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();run(a.root,a.out)
