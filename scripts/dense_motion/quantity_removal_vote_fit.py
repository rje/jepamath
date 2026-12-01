"""Compare correct and same-stock shuffled full-set teaching with genuine insertion replay."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from dense_motion.quantity_real_vote_fit import VoteReader,objective


def set_loss(logits,positive):
    positives=(F.softplus(-logits)*positive).sum()/positive.sum().clamp_min(1)
    hard=logits.masked_fill(positive,-torch.inf).flatten(1).topk(8,dim=1).values
    return positives+F.softplus(hard).mean()


def fit(folder,out,device='cuda',updates=2000):
    out.mkdir(exist_ok=True,parents=True)
    lock=json.loads(Path(__file__).with_name('removal-vote-lock.json').read_text())
    for name,digest in lock.items():assert hashlib.sha256((folder/name).read_bytes()).hexdigest()==digest
    tensor=lambda a:torch.as_tensor(a,device=device)
    with np.load(folder/'removal.npz') as f:
        snapshots=tensor(f['images']).permute(0,3,1,2).float()/255
        empty=tensor(f['empty']).permute(0,3,1,2).float()/255
        points=tensor(f['points']);shuffled=tensor(f['control'])
    with np.load(folder/'real-localized.npz') as f:
        real=tensor(f['scenes']).permute(0,1,2,5,3,4).float()/255
    targets=json.loads(Path(__file__).with_name('real-vote-targets.json').read_text())
    mark=tensor(targets['points'])[:,:,:,0];rect=tensor(targets['rectangles'])[:,:,:,0]
    history=[]
    for seed in (0,1):
        for a,arm in enumerate(('aligned','shuffled')):
            torch.manual_seed(16241+seed);rng=np.random.default_rng(15219+seed)
            net=VoteReader().to(device);net.load_state_dict(torch.load(folder/f'{seed}-aligned.pt',map_location=device,weights_only=True))
            opt=torch.optim.AdamW(net.parameters(),lr=.00025,weight_decay=.0001);log=[]
            for step in range(1,updates+1):
                g=rng.integers(19,size=8);v=rng.integers(2,size=8);i=rng.integers(10,size=8)
                idx=tensor(rng.integers(len(points),size=8));gain=float(rng.uniform(.9,1.1))
                b,h,e=[(real[g,v,k]*gain).clamp(0,1) for k in (i,i+1,0)]
                replay=objective(net,b,h,e,mark[g,v,i],rect[g,v,i])
                logits=net((snapshots[idx]*gain).clamp(0,1),(empty[idx]*gain).clamp(0,1))
                teacher=set_loss(logits,points[shuffled[idx] if a else idx])
                opt.zero_grad(set_to_none=True);(teacher+replay).backward();torch.nn.utils.clip_grad_norm_(net.parameters(),10);opt.step()
                if step%250==0 or step==updates:
                    values=[float(replay.detach()),float(teacher.detach())];assert np.isfinite(values).all()
                    log.append([step,*values]);print('operator_step',(2*seed+a)*updates+step,*values,flush=True)
            torch.save(net.cpu().state_dict(),out/f'{seed}-{arm}.pt');history.append(dict(seed=seed,arm=arm,loss=log))
    (out/'fit.json').write_text(json.dumps(history,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('data',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    fit(a.data,a.out)
