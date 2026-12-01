"""Learn cross-bank corrections to ordinary movement using local movie pixels."""
import argparse
import hashlib
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

ARMS=('calibration','static','movie','wrong')
LOCK='repaint-forecast-pixels-lock.json'


SCALE_ARMS=(*ARMS,'replay')
SCALE_LOCK='repaint-pixel-scale-lock.json'


def training_rows(path,seed):
    with np.load(path) as data:
        keys=data['keys'];take=keys[:,1]==seed
        meta=keys[take];raw=data['raw'][take]
        active=data['active'][take];visible=data['visible'][take]
        lookup={tuple(row):i for i,row in enumerate(meta)}
        assert len(lookup)==len(meta)
        wrong=meta.copy();wrong[:,4]=(wrong[:,4]+1)%8
        idx=np.array([lookup[tuple(row)] for row in wrong], dtype=np.intp)
        good=np.isfinite(active)&visible&visible[idx]
        return raw[good],raw[idx[good]],active[good],data['motion'][take][good]


def prepare(root):
    verdict=json.loads((root/'result.json').read_text())
    if not verdict['qualified']:
        raise ValueError('The registered local-pixel comparison did not qualify')
    upload=root/'upload';upload.mkdir(exist_ok=True)
    digests={}
    for p in (612,614):
        for s in (0,1):
            chunks=[];counts=[]
            for layout in sorted((root/str(p)).glob('*.npz')):
                chunk=training_rows(layout,s)
                if len(chunk[2]):
                    chunks.append(chunk)
                    counts.append(len(chunk[2]))
            x,other,y,logit=(np.concatenate(v) for v in zip(*chunks,strict=True))
            assert len(np.unique(y))==2 and np.isfinite(logit).all()
            dest=upload/f'{p}-{s}.npz'
            np.savez_compressed(dest,raw=x,other=other,y=y,logit=logit,count=counts)
            digests[dest.name]=hashlib.sha256(dest.read_bytes()).hexdigest()
    Path(__file__).with_name(LOCK).write_text(json.dumps(digests,indent=2)+'\n')


class Correction(nn.Module):
    def __init__(self,arm):
        super().__init__()
        self.arm=arm
        self.slope=nn.Parameter(torch.ones(()))
        self.bias=nn.Parameter(torch.zeros(()))
        if arm!='calibration':
            self.encoder=nn.Sequential(nn.Conv2d(15,16,3,padding=1),nn.SiLU(),nn.AvgPool2d(2),
                nn.Conv2d(16,24,3,padding=1),nn.SiLU(),nn.AdaptiveAvgPool2d((2,3)),nn.Flatten())
            self.readout=nn.Sequential(nn.Linear(145,32),nn.SiLU(),nn.Linear(32,1))
            nn.init.zeros_(self.readout[-1].weight);nn.init.zeros_(self.readout[-1].bias)

    def forward(self,raw,native):
        calibrated=self.slope*native+self.bias
        if self.arm=='calibration':return calibrated
        image=raw.float()/128.
        ref=image[:,2]
        delta=image[:,[0,1,3,4]]-ref[:,None]
        if self.arm=='static':delta=torch.zeros_like(delta)
        features=self.encoder(torch.cat((ref,delta.flatten(1,2)),dim=1))
        return calibrated+self.readout(torch.cat((features,native[:,None]/5),dim=1)).flatten()


@lru_cache(maxsize=16)
def fitted(root,panel,seed,arm):
    net=Correction(arm)
    net.load_state_dict(torch.load(root/'results'/f'{panel}-{seed}-{arm}.pt',map_location='cpu',weights_only=True))
    return net.eval()


def fit(data,out,scaled=False):
    from dense_motion.binding_curves_fit import save
    from dense_motion.direction_curriculum_fit import verify
    verify(data,SCALE_LOCK if scaled else LOCK);out.mkdir(parents=True,exist_ok=True)
    arms=SCALE_ARMS if scaled else ARMS
    for bank,p in enumerate((612,614)):
        for s in (0,1):
            with np.load(data/f'{p}-{s}.npz') as z:
                raw,wrong,target,native=(torch.from_numpy(z[k]).cuda() for k in ('raw','other','y','logit'))
                counts=z['count']
                expanded=np.arange(len(counts))
                replay=z['replay'] if scaled else expanded
            starts=np.cumsum(counts)-counts
            for a,arm in enumerate(arms):
                dest=out/f'{p}-{s}-{arm}.pt'
                if dest.exists():continue
                torch.manual_seed(62600+s)
                rng=np.random.default_rng(62610+s)
                net=Correction(arm).cuda()
                optim=torch.optim.AdamW(net.parameters(),lr=.001)
                samples=wrong if arm=='wrong' else raw
                slots=replay if arm=='replay' else expanded
                for step in range(1,3001):
                    layout=slots[rng.integers(len(slots),size=96)]
                    idx=torch.from_numpy(starts[layout]+(rng.random(96)*counts[layout]).astype(int)).cuda()
                    flips=tuple(d for d in (-2,-1) if rng.integers(2))
                    images=samples[idx] if arm!='calibration' else None
                    if images is not None and flips:images=images.flip(flips)
                    score=net(images,native[idx])
                    loss=nn.functional.binary_cross_entropy_with_logits(score,target[idx])
                    optim.zero_grad(set_to_none=True);loss.backward();optim.step()
                    if step%500==0:
                        assert torch.isfinite(loss)
                        print('pixel_step',((bank*2+s)*len(arms)+a)*3000+step,p,s,arm,step,float(loss.detach()),flush=True)
                save(dest,net.state_dict())


@torch.inference_mode()
def predictions(model,raw,logit,visible):
    answer=logit.copy()
    rows=np.flatnonzero(visible)
    for batch in np.array_split(rows,max(1,(len(rows)+255)//256)):
        if not len(batch):continue
        inputs=torch.from_numpy(raw[batch]);native=torch.from_numpy(logit[batch])
        z=sum(model(inputs.flip(f) if f else inputs,native) for f in ((),(-1,),(-2,),(-1,-2)))*.25
        answer[batch]=z.numpy()
    return answer


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('data',type=Path)
    p.add_argument('out',type=Path,nargs='?')
    p.add_argument('--prepare',action='store_true')
    p.add_argument('--scaled',action='store_true')
    a=p.parse_args()
    if a.prepare:prepare(a.data)
    else:fit(a.data,a.out,a.scaled)
