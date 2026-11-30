"""Compare center predictors trained on matched cap-localization videos with different connector coats."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import torch
from torch import nn
from dense_motion.model import DenseMotion
from dense_motion.direction_curriculum_fit import verify
from dense_motion.binding_curves_fit import save
from instance_discovery.objective import detector_loss

ARMS=('tray','varied')
END=2000
LOCK='repaint-center-lock.json'


def model():
    net=DenseMotion()
    net.output=nn.Conv2d(12,1,1)
    return net


def qualify(root):
    out=root/'upload';out.mkdir(exist_ok=True)
    coverage={}
    for c in range(4):
        with np.load(root/'train'/f'{c}.npz') as z:
            ids=z['ids'];n=z['count'][:,0]
            assert len(set(ids))==len(ids)==24 and (ids//1000000==476).all()
            assert (n==3).sum()==(n==4).sum()==12
            rgb=z['rgb'][:,0];pts=z['points'][:,0];actual=z['actual'][:,0]
            assert rgb.shape==(24,2,4,128,128,3) and pts.shape==(24,2,4,5,2)
            for row,num in enumerate(n):
                assert (pts[row,:,:,:num]>=0).all() and (pts[row,:,:,num:]==-1).all()
                assert np.all(z['keep'][row][tuple(pts[row,:,:,:num].reshape(-1,2).T)])
            v=np.array(json.loads((root/'train'/f'audit-{c}.json').read_text())['coverage'])
            cells=[]
            for q in (0,1):
                a=v[v[:,1]==q];expected=a[:,2].sum()
                assert (a[:,3]==a[:,2]).all() and a[:,4].sum()>=.99*expected and (a[:,5]==a[:,2]).all()
                cells.append(dict(points=int(expected),inside=int(a[:,3].sum()),within_two=int(a[:,4].sum()),min_center_gap=float(a[:,6].min())))
            shifts=np.linalg.norm(pts[:,1]-pts[:,0],axis=-1)
            valid=pts[:,0,:,:,0]>=0
            opposite=np.linalg.norm(pts[:,0]-actual[:,1],axis=-1)
            assert (opposite[valid]<=2).mean()>=.99
            coverage[c]=dict(coats=cells,three=int((n==3).sum()),four=int((n==4).sum()),
                             other_coat_within_two=float((opposite[valid]<=2).mean()),mean_center_shift=float(shifts[valid].mean()))
            np.savez_compressed(out/f'{c}.npz',rgb=rgb,points=pts,empty=z['empty'])
    for s in (0,1):
        shutil.copyfile(root.parent/'close-pair-paint'/'results'/f'{s}-crossed-6000.pt',out/f'start-{s}.pt')
    files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.iterdir())}
    assert len(files)==6
    Path(__file__).with_name(LOCK).write_text(json.dumps(files,indent=2)+'\n')
    (root/'coverage.json').write_text(json.dumps(coverage,indent=2)+'\n')


def heatmaps(points):
    y,x=torch.meshgrid(torch.arange(128,device=points.device),torch.arange(128,device=points.device),indexing='ij')
    centers=points.float()
    present=centers[...,0]>=0
    # Build the same two-pixel Gaussian used in the original discovery decoder.
    d=(y-centers[...,0,None,None]).square()+(x-centers[...,1,None,None]).square()
    return (torch.exp(-d/8)*present[...,None,None]).amax(-3,keepdim=True)


def fit(source,out):
    verify(source,LOCK)
    out.mkdir(exist_ok=True,parents=True)
    records={k:[] for k in ('rgb','points','empty')}
    for c in range(4):
        with np.load(source/f'{c}.npz') as z:
            for k in records:records[k].append(z[k])
    rgb,points,empty=[torch.from_numpy(np.concatenate(records[k])).cuda() for k in records]
    # Cache heatmaps by layout; no rasterized physical targets enter the upload.
    targets=torch.cat([heatmaps(block) for block in points.split(8)],dim=0)
    for s in (0,1):
        weights=torch.load(source/f'start-{s}.pt',weights_only=True,map_location='cpu')
        backbone={k:v for k,v in weights.items() if not k.startswith('output.')}
        for j,arm in enumerate(ARMS):
            if (out/f'{s}-{arm}-{END}.pt').exists():continue
            torch.manual_seed(476941+s)
            net=model().cuda().to(memory_format=torch.channels_last)
            missing,extra=net.load_state_dict(backbone,strict=False)
            assert missing==['output.weight','output.bias'] and not extra
            rng=np.random.default_rng(476319+s)
            opt=torch.optim.AdamW(net.parameters(),lr=.0003)
            for step in range(1,END+1):
                layout=rng.integers(96,size=12);view=rng.integers(4,size=12)
                draws=rng.integers(2,size=12)
                coat=draws if arm=='varied' else np.zeros(12,int)
                blank=torch.from_numpy(rng.random(12)<.125).cuda()
                pics=torch.where(blank[:,None,None,None],empty[layout],rgb[layout,coat,view])
                target=targets[layout,coat,view]*(~blank[:,None,None,None])
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    logits=net(pics)
                err=detector_loss(logits.float(),target)
                err.backward();opt.step()
                if step%100==0:
                    assert torch.isfinite(err)
                    print('center_step',(2*s+j)*END+step,s,arm,float(err.detach()),flush=True)
                if step in (500,END):save(out/f'{s}-{arm}-{step}.pt',net.state_dict())


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('out',type=Path,nargs='?')
    a=p.parse_args()
    if a.out:fit(a.root,a.out)
    else:qualify(a.root)
