from pathlib import Path
import argparse
import numpy as np
import torch
from torch.nn import functional as F
from dense_motion.quantity_motion_affinities import Net,loss
def tensor(x,device):return torch.as_tensor(x,device=device)
def rgb(a,device):return tensor(a,device).permute(0,3,1,2).float()/127.5-1
def run(sparse,replay,out,steps,device):
    with np.load(replay/'fit.npz') as data:images=data['rgb'];masks=data['teach'][:,1::2,1::2].copy()
    with np.load(replay/'centers.npz') as data:heat=data['heat'].astype('float32')
    with np.load(sparse/'sparse.npz') as data:photos=data['rgb'];layouts=data['layout'];targets={arm:data[arm] for arm in ('faithful','shuffled')}
    eligible=[np.flatnonzero(layouts==k) for k in np.unique(layouts)]
    for seed in (0,1):
        for arm,target in targets.items():
            torch.manual_seed(23051+seed);rng=np.random.default_rng(8150+seed);model=Net().to(device)
            model.load_state_dict(torch.load(sparse/f'initial-{seed}.pt',weights_only=True,map_location=device))
            opt=torch.optim.AdamW(model.parameters(),lr=.00035,weight_decay=.004)
            sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00004)
            for j in range(steps):
                ix=rng.integers(len(images),size=8);selected=[rng.choice(eligible[i]) for i in rng.integers(len(eligible),size=8)]
                x=torch.cat([rgb(images[ix],device),rgb(photos[selected],device)])
                z=model(x);rehearsal=loss(z[:8],tensor(masks[ix],device),tensor(heat[ix],device));y=tensor(target[selected],device)
                known=y>=0;raw=F.binary_cross_entropy_with_logits(z[8:,4:6],y.clamp_min(0).float(),reduction='none')
                per=(raw*known).sum((1,2,3))/known.sum((1,2,3)).clamp_min(1);err=rehearsal+per.mean()
                if not torch.isfinite(err):raise RuntimeError('Nonfinite optimization loss')
                opt.zero_grad(set_to_none=True);err.backward();opt.step();sch.step()
                if j==0 or (j+1)%50==0:print('operator_step',(2*seed+int(arm=='shuffled'))*steps+j+1,arm,seed,round(err.item(),4),flush=True)
            dest=out/arm;dest.mkdir(exist_ok=True,parents=True);torch.save(model.cpu().state_dict(),dest/f'affinity-{seed}.pt')
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('sparse',type=Path);ap.add_argument('replay',type=Path);ap.add_argument('out',type=Path);ap.add_argument('--steps',type=int,default=300);ap.add_argument('--device',default='cuda');a=ap.parse_args();run(a.sparse,a.replay,a.out,a.steps,a.device)

