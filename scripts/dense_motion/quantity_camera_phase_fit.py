"""Train a physical point detector across all phases of its strided feature grid."""
from pathlib import Path
import json
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from dense_motion.quantity_arrangement_exposure import load_experiences, step_loss
from dense_motion.quantity_partial_stock_fit import StockReader


def crop_at_offsets(tensor, starts, height, width):
    batch = torch.arange(len(tensor),device=tensor.device)[:,None,None]
    y = starts[:,0,None]+torch.arange(height,device=tensor.device)
    x = starts[:,1,None]+torch.arange(width,device=tensor.device)
    return tensor.permute(0,2,3,1)[batch,y[:,:,None],x[:,None,:]].permute(0,3,1,2)


def translate_rgb(images, shifts):
    h,w=images.shape[-2:]
    buffer=F.pad(images,(8,8,8,8),mode='replicate')
    return crop_at_offsets(buffer,4-shifts,h+8,w+8)


def restore_teacher_grid(field, shifts, height, width):
    whole=torch.div(shifts,2,rounding_mode='trunc')
    residual=shifts*.5-whole
    cropped=crop_at_offsets(field,2+whole,height,width)
    return torch.cat((cropped[:,:1],cropped[:,1:]-residual[:,:,None,None]),dim=1)


class TrainingViews(nn.Module):
    def __init__(self, reader, varied, rng):
        super().__init__()
        self.reader=reader
        self.varied=varied
        self.rng=rng

    def forward(self, reference, middle, final):
        draws=self.rng.integers(-1,3,size=(len(final),2))
        if not self.varied:
            draws.fill(0)
        shifts=torch.as_tensor(draws,device=final.device)
        rgb=translate_rgb(torch.cat((reference,middle,final),dim=1),shifts)
        field=self.reader(*rgb.split(3,dim=1))
        return restore_teacher_grid(field,shifts,final.shape[-2]//2,final.shape[-1]//2)


def fit(base,arrangements,output,bank):
    assert bank in ('fixed','varied')
    data=load_experiences(base,arrangements,'cuda')
    output.mkdir(parents=True,exist_ok=True)
    progress=0
    for seed in (0,1):
        for arm in ('fixed','jitter'):
            snapshots=[output/f'{seed}-{arm}-{t}.pt' for t in (2400,9600)]
            if all(p.is_file() for p in snapshots):
                probe=StockReader()
                for p in snapshots:
                    state=torch.load(p,map_location='cpu',weights_only=True)
                    probe.load_state_dict(state)
                    if not all(torch.isfinite(v).all() for v in state.values()):
                        raise ValueError(f'Nonfinite saved checkpoint {p.name}')
                progress+=9600
                print(f'Restored both checkpoints for seed {seed}, {arm}.',flush=True)
                print('operator_step',progress,flush=True)
                continue
            torch.manual_seed(20500+seed)
            rng=np.random.default_rng(20500+seed)
            placement_rng=np.random.default_rng(87200+seed)
            phase_rng=np.random.default_rng(90300+seed)
            reader=StockReader().cuda()
            training=TrainingViews(reader,arm=='jitter',phase_rng)
            optimizer=torch.optim.Adam(reader.parameters(),lr=.001)
            for step in range(1,9601):
                loss=step_loss(training,data,rng,placement_rng,bank)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                progress+=1
                if step%200==0:
                    print('operator_step',progress,flush=True)
                if step in (2400,9600):
                    destination=output/f'{seed}-{arm}-{step}.pt'
                    temporary=destination.with_suffix('.partial')
                    torch.save(reader.state_dict(),temporary)
                    temporary.replace(destination)


if __name__=='__main__':
    design=json.loads((Path(sys.argv[4])/'design.json').read_text())
    fit(*map(Path,sys.argv[1:4]),design['bank'])
