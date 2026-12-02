"""Learn cargo pixels in single-view patches, then fit the established category reader."""
from argparse import ArgumentParser
from pathlib import Path
import json

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from dense_motion.quantity_paired_event import fit as fit_categories


class CargoMask(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers=nn.Sequential(nn.Conv2d(3,24,5,padding=2),nn.SiLU(),
                                  nn.Conv2d(24,24,3,padding=2,dilation=2),nn.SiLU(),
                                  nn.Conv2d(24,16,3,padding=1),nn.SiLU(),nn.Conv2d(16,1,1))

    def forward(self, rgb):
        return self.layers(rgb.permute(0,3,1,2).float()/255)[:,0]


def load_data(folder):
    groups={}
    for name,n in [('ordinary',1024),('higher',128),('zero',128)]:
        shards=[]
        for path in sorted(folder.glob(name+'-*.npz')):
            with np.load(path) as f:shards.append({k:f[k] for k in f.files})
        group={k:np.concatenate([part[k] for part in shards]) for k in shards[0]}
        assert len(group['layout'])==len(np.unique(group['layout']))==n
        for k in ('mask','allowed'):group[k]=np.unpackbits(group[k],axis=-1,count=24).astype(bool)
        groups[name]=group
    return groups


def train_mask(groups,seed,offset,dest):
    device=torch.device('cuda');torch.manual_seed(30981+seed)
    rng=np.random.default_rng(85631+seed)
    model=CargoMask().to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
    for step in range(1,3001):
        group='higher' if step%8==1 else 'ordinary'
        if step%16==3:group='zero'
        d=groups[group]
        i=rng.integers(len(d['layout']),size=64);j=rng.integers(d['rgb'].shape[1],size=64)
        t=d['times'][i,j,2,rng.integers(16,size=64)]
        x=torch.as_tensor(d['rgb'][i,j,t],device=device)
        y=torch.as_tensor(d['mask'][i,j,t],device=device).float()
        valid=torch.as_tensor(d['allowed'][i,j,t],device=device)
        logits=model(x)
        ce=F.binary_cross_entropy_with_logits(logits,y,reduction='none')
        prob=logits.sigmoid()*valid
        dice=1-(2*(prob*y).sum()+1)/(prob.sum()+y.sum()+1)
        loss=(ce*valid).sum()/valid.sum().clamp_min(1)+dice
        optimizer.zero_grad();loss.backward();optimizer.step()
        if step%500==0:print('update_step',offset+step,seed,'cargo_mask',float(loss.item()),flush=True)
    torch.save(model.state_dict(),dest/f'mask{seed}.pt')
    return model.eval()


@torch.inference_mode()
def frame_evidence(model,rgb,allowed,proj,return_mask=False):
    device=next(model.parameters()).device
    coord=torch.arange(24,device=device,dtype=torch.float32)
    probabilities=model(torch.as_tensor(rgb,device=device)).sigmoid()
    probabilities*=torch.as_tensor(allowed,device=device)
    confidence=probabilities.flatten(1).topk(2).values.mean(1)
    active=probabilities>=.5
    valid=active.sum((1,2))>=2
    weight=probabilities*active
    loc=torch.as_tensor(proj,device=device)
    axis=loc[:,0,None,None]+loc[:,1,None,None]*coord[None,:,None]+loc[:,2,None,None]*coord[None,None,:]
    position=(axis*weight).sum((1,2))/weight.sum((1,2)).clamp_min(1e-7)
    evidence=torch.stack([confidence,position*valid,valid.float()],-1).cpu().numpy()
    if return_mask:return evidence,active.cpu().numpy()
    return evidence


def summarize(x):
    block=x.reshape(*x.shape[:-2],4,4,3)
    confidence,position,valid=block[...,0],block[...,1],block[...,2]
    w=confidence*valid
    pos=(position*w).sum(-1)/np.maximum(w.sum(-1),1e-7)
    return np.stack([confidence.mean(-1),confidence.max(-1),pos,valid.mean(-1)],axis=-1).reshape(*x.shape[:-2],16)


def extract(model,d):
    images=d['rgb'].reshape(-1,24,24,3);available=d['active'].ravel()
    permits=d['allowed'].reshape(-1,24,24);projs=d['proj'].reshape(-1,3)
    frames=np.zeros((len(images),3),np.float32);ids=np.flatnonzero(available)
    for first in range(0,len(ids),512):
        use=ids[first:first+512]
        frames[use]=frame_evidence(model,images[use],permits[use],projs[use])
    frames=frames.reshape(*d['rgb'].shape[:3],3)
    ns,nc=d['rgb'].shape[:2]
    ix=d['times']
    clips=frames[np.arange(ns)[:,None,None,None],np.arange(nc)[None,:,None,None],ix]
    return summarize(clips)[:,:,:,None,:]


def main():
    parser=ArgumentParser()
    parser.add_argument('source',type=Path);parser.add_argument('dest',type=Path)
    args=parser.parse_args();args.dest.mkdir(exist_ok=True,parents=True)
    observed=load_data(args.source);values={name:[] for name in observed}
    for seed in (0,1):
        net=train_mask(observed,seed,seed*3000,args.dest)
        for name,data in observed.items():values[name].append(extract(net,data))
    groups={}
    for name,data in observed.items():
        x=np.stack(values[name],axis=1);mask=np.ones((len(x),*x.shape[2:-1]),bool)
        groups[name]=((x,mask,data['start'],data['target']),data['categories'])
    offset=6000
    for seed in (0,1):
        for arm in ('paired','blind','shuffled','visual_shuffled'):
            fit_categories(groups,seed,arm,args.dest,offset);offset+=3000
    (args.dest/'fit.json').write_text(json.dumps({'mask_updates':3000,'category_updates':3000,'seeds':2})+'\n')


if __name__=='__main__':main()
