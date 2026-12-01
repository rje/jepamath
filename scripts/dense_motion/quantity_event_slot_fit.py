"""Fit two unordered signed visual events from genuine ordered RGB exposures."""
import argparse
import math
from pathlib import Path

import torch
from torch import nn
from dense_motion.quantity_signed_frame_fit import SignedReader,fit


class EventSlots(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=SignedReader().map[:-1]
        self.coord=nn.Linear(2,32)
        self.queries=nn.Parameter(torch.randn(2,32)*.1)
        self.decoder=nn.TransformerDecoderLayer(32,4,dim_feedforward=64,dropout=0.,batch_first=True)
        self.classify=nn.Linear(32,3)
        self.query_projection=nn.Linear(32,32)
        self.key_projection=nn.Linear(32,32)
        y,x=torch.meshgrid(torch.linspace(-1,1,24),torch.linspace(-1,1,32),indexing='ij')
        self.register_buffer('coords',torch.stack((x,y),dim=-1).reshape(1,-1,2))

    def forward(self,before,after,reference):
        features=self.encoder(torch.cat((after,after-before,after-reference,before-reference),dim=1))
        memory=features.flatten(2).transpose(1,2)+self.coord(self.coords)
        slots=self.decoder(self.queries.expand(len(before),-1,-1),memory)
        locations=self.query_projection(slots)@self.key_projection(memory).transpose(1,2)/math.sqrt(32)
        return self.classify(slots),locations


def slot_loss(output,positive):
    classes,locations=output
    batch=classes.shape[0];cells=locations.shape[-1]
    flat=positive.flatten(1)
    values,indices=flat.int().topk(2,dim=-1)
    active=values.bool()
    target_class=torch.where(active,indices//cells,2)
    target_cell=indices%cells
    class_cost=-classes.log_softmax(-1)
    location_cost=-locations.log_softmax(-1)
    def assignment(order):
        c=class_cost.gather(2,target_class[:,order,None]).squeeze(2)
        xy=location_cost.gather(2,target_cell[:,order,None]).squeeze(2)
        return (c+xy*active[:,order]).sum(1)
    return torch.minimum(assignment([0,1]),assignment([1,0])).sum()/batch


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('data',type=Path);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();fit(a.data,a.out,model=EventSlots,criterion=slot_loss)
