"""Learn local signed object changes from ordered real photographs and their reference."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from dense_motion.quantity_real_vote_fit import VoteReader


class SignedReader(nn.Module):
    def __init__(self):
        super().__init__()
        self.map=VoteReader().map;self.map[0]=nn.Conv2d(12,24,5,2,2)

    def forward(self,before,after,reference):
        before,after=torch.cat((before,after)),torch.cat((after,before))
        ref=reference.repeat(2,1,1,1)
        logit=self.map(torch.cat((after,after-before,after-ref,before-ref),dim=1))[:,0]
        return torch.stack(logit.chunk(2),dim=1)


def objective(logits,positive):
    pos=(F.softplus(-logits)*positive).sum()/positive.sum().clamp_min(1)
    neg=logits.masked_fill(positive,-torch.inf).flatten(2).topk(12,dim=-1).values
    return pos+F.softplus(neg).mean()


def fit(folder,out,device='cuda',updates=2000,model=SignedReader,criterion=objective):
    path=folder/'signed-frames.npz'
    assert hashlib.sha256(path.read_bytes()).hexdigest()=='b0ddd8dd142b9db042c61d453615c257ff0cdbd59d9556b90deffec7f303529d'
    with np.load(path) as f:
        scenes=torch.tensor(f['scenes'],device=device).permute(0,1,2,5,3,4).float()/255
        records=f['records'];target=torch.tensor(f['points'],device=device);other=f['other']
    groups={(v,d):np.where((records[:,1]==v)&(records[:,3]==d))[0] for v in (0,1) for d in (1,2)}
    out.mkdir(exist_ok=True,parents=True);logs=[]
    for seed in (0,1):
        for arm,name in enumerate(('aligned','shuffled')):
            torch.manual_seed(7101+seed);rng=np.random.default_rng(7831+seed)
            net=model().to(device);opt=torch.optim.AdamW(net.parameters(),lr=.0005,weight_decay=.0001);log=[]
            for step in range(1,updates+1):
                sign=rng.integers(-2,3,16);view=rng.integers(2,size=16)
                idx=np.array([rng.choice(groups[v,max(1,abs(d))]) for v,d in zip(view,sign)])
                g,_,k,d=records[idx].T.copy()
                zeros=sign==0;g[zeros]=rng.integers(19,size=zeros.sum());k[zeros]=rng.integers(11,size=zeros.sum())
                prev=k+(sign<0)*d;next_=k+(sign>0)*d
                gain=float(rng.uniform(.9,1.1))
                def observe(frames):
                    shift=torch.as_tensor(rng.uniform(-10.,10.,size=(16,3,1,1)),device=device,dtype=torch.float32)/255
                    return (frames*gain+shift).clamp(0,1)
                b=observe(scenes[g,view,prev]);a=observe(scenes[g,view,next_]);bg=(scenes[g,view,0]*gain).clamp(0,1)
                mark=target[other[idx] if arm else idx]
                positive=torch.stack([mark&torch.tensor(rule,device=device)[:,None,None] for rule in (sign>0,sign<0)],1)
                loss=criterion(net(b,a,bg),positive)
                opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),10);opt.step()
                if step%250==0 or step==updates:
                    val=float(loss.detach());assert np.isfinite(val);log.append([step,val])
                    print('operator_step',(2*seed+arm)*updates+step,val,flush=True)
            torch.save(net.cpu().state_dict(),out/f'{seed}-{name}.pt');logs.append(dict(seed=seed,arm=name,loss=log))
    (out/'fit.json').write_text(json.dumps(logs,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('data',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    fit(a.data,a.out)
