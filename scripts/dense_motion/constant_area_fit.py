"""Learn ordinary pair relations from the equal-area display's filmed departures."""
import argparse
from pathlib import Path
import numpy as np
import torch
from torch import nn
from dense_motion.extra_removal_fit import draw
from dense_motion.passive_contact_fit import save,verify

ARMS=('direction','distance','shifted')


class PairReader(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('center',torch.zeros(17));self.register_buffer('scale',torch.ones(17))
        self.readout=nn.Sequential(nn.Linear(17,48),nn.SiLU(),nn.Linear(48,1))

    def forward(self,x):
        return self.readout((x-self.center)/self.scale).squeeze(-1)


def train(root,out,*,lock='constant-area-lessons-lock.json',arms=None,steps=4000,training_file='training.npz',step_offset=0,sampler=draw):
    if arms is None:
        arms=[(name,'distance' if name=='distance' else 'x','shift' if name=='shifted' else 'y') for name in ARMS]
    verify(root,lock);out.mkdir(exist_ok=True,parents=True)
    for s in (0,1):
        with np.load(root/training_file.format(seed=s)) as d:
            fields={key for _,features,labels in arms for key in (features,labels)}
            bank={k:torch.from_numpy(d[k]).cuda() for k in fields}
            table,count=d['table'],d['count']
        for a,(name,features,labels) in enumerate(arms):
            path=out/f'{s}-{name}.pt'
            if path.exists():continue
            torch.manual_seed(534100+s);rng=np.random.default_rng(534200+s)
            x=bank[features];y=bank[labels]
            net=PairReader().cuda();net.center.copy_(x.mean(0));net.scale.copy_(x.std(0,unbiased=False).clamp_min(.01))
            opt=torch.optim.AdamW(net.parameters(),lr=.001)
            for step in range(1,steps+1):
                idx=sampler(rng,table,count,96)
                loss=nn.functional.binary_cross_entropy_with_logits(net(x[idx]),y[idx])
                opt.zero_grad(set_to_none=True);loss.backward();opt.step()
                if step%500==0:
                    assert torch.isfinite(loss)
                    print('equal_area_step',step_offset+(len(arms)*s+a)*steps+step,s,name,float(loss.detach()),flush=True)
            save(path,net.state_dict())


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('out',type=Path);a=p.parse_args();train(a.root,a.out)
