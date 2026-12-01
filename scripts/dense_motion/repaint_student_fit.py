"""Learn ordinary marker maps from aligned, self, or misaligned repaint footage."""
import argparse
from pathlib import Path
import numpy as np
import torch
from dense_motion.binding_curves_fit import save
from dense_motion.direction_curriculum_fit import verify
from dense_motion.repaint_center_fit import heatmaps,model
from instance_discovery.objective import detector_loss

ARMS=('aligned','self','opposite')
LOCK='repaint-motion-student-lock.json'


def fit(source,out):
    verify(source,LOCK);out.mkdir(exist_ok=True,parents=True)
    with np.load(source/'observations.npz') as d:
        rgb,empty=[torch.from_numpy(d[key]).cuda() for key in ('rgb','empty')]
        points=d['points']
    for seed in (0,1):
        targets=torch.from_numpy(points[seed]).cuda()
        weights=torch.load(source/f'start-{seed}.pt',map_location='cpu',weights_only=True)
        for a,name in enumerate(ARMS):
            path=out/f'{seed}-{name}.pt'
            if path.is_file():continue
            torch.manual_seed(572101+seed)
            rng=np.random.default_rng(572211+seed)
            net=model().cuda().to(memory_format=torch.channels_last)
            net.load_state_dict(weights)
            opt=torch.optim.AdamW(net.parameters(),lr=.0001)
            for step in range(1,2001):
                layout=rng.integers(len(rgb),size=12);view=rng.integers(8,size=12)
                coat=rng.integers(2,size=12)
                blank=torch.from_numpy(rng.random(12)<.125).cuda()
                image=torch.where(blank[:,None,None,None],empty[layout],rgb[layout,coat,view])
                target=heatmaps(targets[layout,coat,view,a])*(~blank[:,None,None,None])
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    logits=net(image)
                error=detector_loss(logits.float(),target)
                error.backward();opt.step()
                if step%250==0:
                    assert torch.isfinite(error)
                    print('center_step',(3*seed+a)*2000+step,seed,name,float(error.detach()),flush=True)
            save(path,net.state_dict())


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();fit(a.root,a.out)
