from argparse import ArgumentParser
from pathlib import Path
import numpy as np,torch
from torch import nn
from torch.nn import functional as F
arms=('native-near','dual-far','dual-near')
def represent(data,arm):
    xs=data['x'].astype(np.float32)
    if arm.startswith('native'):
        return np.column_stack((xs[:,:51],xs[:,-2])),data['pts'][:,3]==1,data['yn']
    return xs,np.ones(len(xs),bool),data['yd']
def network(width):return nn.Sequential(nn.Linear(width,64),nn.LayerNorm(64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,1))
def fit(folder,dest,steps=400,device='cuda'):
    dest.mkdir(exist_ok=True,parents=True)
    for seed in (0,1):
        with np.load(folder/f'fit-{seed}.npz') as z:data={k:z[k] for k in z.files}
        for ai,arm in enumerate(arms):
            xs,keep,y=represent(data,arm);off=data['offset'];sched=data['schedule']
            frames=[np.flatnonzero(keep[a:b])+a for a,b in zip(off[:-1],off[1:])]
            used=np.concatenate([v for v,s in zip(frames,sched) if arm!='dual-far' or s!=0])
            mean=xs[used].mean(0);std=xs[used].std(0).clip(.03,None)
            x=torch.as_tensor(np.clip((xs-mean)/std,-8,8),device=device);target=torch.as_tensor(y,device=device)
            torch.manual_seed(5400+seed);rng=np.random.default_rng(9350+seed)
            net=network(x.shape[1]).to(device)
            opt=torch.optim.AdamW(net.parameters(),lr=.0007,weight_decay=.003)
            decay=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.0001)
            for step in range(steps):
                scene=rng.choice(np.flatnonzero(sched!=2),16)
                if arm=='dual-far':scene=scene+(sched[scene]==0)
                replay=rng.choice(np.flatnonzero(sched==2),8)
                idx=np.concatenate([frames[j] for j in np.r_[scene,replay]])
                v=net(x[idx])[:,0];truth=target[idx];pos=truth>0
                loss=F.softplus(-v[pos]).mean()+F.softplus(v[~pos]).mean()
                opt.zero_grad(set_to_none=True);loss.backward();opt.step();decay.step()
                if (step+1)%50==0:print('operator_step',(3*seed+ai)*steps+step+1,'loss',float(loss.detach()),flush=True)
            torch.save(dict(state=net.cpu().state_dict(),mean=torch.tensor(mean),std=torch.tensor(std)),dest/f'{seed}-{arm}.pt')
if __name__=='__main__':
    cli=ArgumentParser();cli.add_argument('folder',type=Path);cli.add_argument('dest',type=Path);a=cli.parse_args();fit(a.folder,a.dest)
