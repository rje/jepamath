"""Long matched learning curves, with zero, signed or magnitude distance-change inputs."""
import argparse
from pathlib import Path
import numpy as np
import torch
from torch import nn
from dense_motion.direction_curriculum_fit import read,verify,draw_table,sample_batch
from dense_motion.crowded_binding_fit import model

ARMS=('raw','signed','magnitude')
CHECKPOINTS=(2000,8000,32000,100000)


class BindingModel(nn.Module):
    def __init__(self,arm):
        super().__init__()
        self.base=model()
        self.distance=nn.Linear(9,96,bias=False)
        nn.init.zeros_(self.distance.weight)
        self.arm=arm

    def forward(self,x):
        if self.arm=='raw':
            change=torch.zeros_like(x[:,:,0,0])
        else:
            dist=32*torch.linalg.vector_norm(x[:,:,0,:2]-x[:,:,1,:2],dim=-1)
            signed=dist-dist[:,:1]
            change=(signed.abs() if self.arm=='magnitude' else signed)*x[:,:,0,2]*x[:,:,1,2]
        h=self.base[1](self.base[0](x))+self.distance(change)
        for layer in list(self.base.children())[2:]:
            h=layer(h)
        return h


def save(path,content):
    tmp=path.with_suffix('.partial')
    torch.save(content,tmp)
    tmp.replace(path)


def train(fresh_root,replay_root,out):
    verify(fresh_root,'direction-curriculum-lock.json')
    verify(replay_root,'crowded-binding-lock.json')
    out.mkdir(exist_ok=True,parents=True);resume=out/'progress.pt'
    for s in (0,1):
        fresh=read(fresh_root,s);old=read(replay_root,s)
        table,counts=draw_table(fresh);ok=np.isfinite(old['y'])
        xx=[torch.from_numpy(a).cuda() for a in (old['x'][ok],fresh['x'])]
        yy=[torch.from_numpy(a.astype(np.float32)).cuda() for a in (old['y'][ok],fresh['y'])]
        for j,arm in enumerate(ARMS):
            finished=out/f'{s}-{arm}-100000.pt'
            if finished.exists():continue
            torch.manual_seed(409732+s);rng=np.random.default_rng(413226+s)
            net=BindingModel(arm).cuda();opt=torch.optim.AdamW(net.parameters(),lr=.0015)
            start=0
            if resume.exists():
                prev=torch.load(resume,map_location='cuda',weights_only=False)
                if prev['seed']==s and prev['arm']==arm:
                    net.load_state_dict(prev['weights']);opt.load_state_dict(prev['optimizer'])
                    rng.bit_generator.state=prev['rng'];start=prev['step']
            for step in range(start+1,100001):
                x,target=sample_batch(rng,table,counts,xx,yy,'both_mixed')
                loss=nn.functional.binary_cross_entropy_with_logits(net(x).flatten(),target)
                opt.zero_grad(set_to_none=True);loss.backward();opt.step()
                if step%1000==0:
                    assert torch.isfinite(loss)
                    print('curve_step',(s*3+j)*100000+step,s,arm,float(loss.detach()),flush=True)
                if step%4000==0 or step==2000:
                    if step in CHECKPOINTS:save(out/f'{s}-{arm}-{step}.pt',net.state_dict())
                    save(resume,dict(seed=s,arm=arm,step=step,weights=net.state_dict(),
                                     optimizer=opt.state_dict(),rng=rng.bit_generator.state))
            assert finished.exists()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('fresh',type=Path);p.add_argument('replay',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();train(a.fresh,a.replay,a.out)
