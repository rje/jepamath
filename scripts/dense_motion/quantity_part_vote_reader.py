"""Learn which visible parts vote for a common site, alongside a sparse inventory head."""
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from dense_motion.quantity_partial_stock_fit import StockReader, loss_for
from dense_motion.quantity_region_competition import object_loss


class PartVoteReader(StockReader):
    def __init__(self):
        super().__init__()
        point_head = self.map[-1]
        # Initialize the point output exactly as in the preceding three-channel reader.
        self.map = self.map[:-1]
        self.point_head = point_head
        self.vote_head = nn.Conv2d(32, 16, 1)
        nn.init.zeros_(self.vote_head.bias)
        with torch.no_grad():
            self.vote_head.bias[:4] = -3
            self.vote_head.bias[12:] = -3.5

    def forward(self, empty, middle, final):
        x = torch.cat((final, final-empty, final-middle), dim=1)
        features = self.map(x)
        return self.up(self.point_head(features)), self.up(self.vote_head(features))


def vote_loss(field, vectors, log_mass, weights):
    score = field[:, 0]
    part = weights > 0
    positive = F.softplus(-score)[part].sum() / part.sum().clamp_min(1)
    negatives = F.softplus(score).masked_fill(part, 0).flatten(1).sort(descending=True).values
    counts = (3*part.sum((1,2))).clamp_min(1).minimum((~part).sum((1,2)))
    ranks = torch.arange(negatives.shape[1],device=field.device)
    negative = ((negatives*(ranks[None]<counts[:,None])).sum(1)/counts.clamp_min(1)).mean()
    delta = F.smooth_l1_loss(field[:,1:3],vectors,reduction='none').mean(1)
    mass = F.smooth_l1_loss(field[:,3],log_mass,reduction='none')
    regression = ((delta+mass)*weights).sum()/weights.sum().clamp_min(1)
    return positive+negative+regression


def fit(data_dir, vote_dir, output, updates=9600):
    with np.load(data_dir/'lessons.npz') as f:
        ns=f['n'];supp=np.flatnonzero(f['partial']);core=np.flatnonzero(~f['partial'])
        data={k:torch.from_numpy(f[k]).cuda() for k in ('images','films','masks','offsets','background')}
    with np.load(data_dir/'regions.npz') as f:
        regions=torch.from_numpy(f['regions']).cuda()
        centers=torch.from_numpy(f['offsets']).cuda().float()
    with np.load(vote_dir/'votes.npz') as f:
        target=torch.from_numpy(f['targets']).cuda().float()
        weight=torch.from_numpy(f['weight']).cuda().float()
    rgb=data['images'].permute(0,3,1,2).float()/255
    assert len(supp)==len(regions)==len(target)
    output.mkdir(parents=True,exist_ok=True)
    progress=0
    for seed in (0,1):
        for arm in ('aligned','deranged'):
            torch.manual_seed(20500+seed);rng=np.random.default_rng(20500+seed)
            net=PartVoteReader().cuda();opt=torch.optim.Adam(net.parameters(),lr=.001)
            for step in range(1,updates+1):
                which=rng.integers(len(regions),size=12)
                idx=np.r_[rng.choice(core,12),supp[which]];n=ns[idx]
                mid=1+(rng.random(24)*(n-1)).astype(int)
                flip=torch.as_tensor(rng.integers(2,size=24),device=rgb.device)
                gain=torch.as_tensor(rng.uniform(.8,1.2,size=(24,1,1,1)),dtype=rgb.dtype,device=rgb.device)
                def image(t):
                    x=rgb[data['films'][idx,t]]
                    return (torch.where(flip[:,None,None,None].bool(),x.flip([-1]),x)*gain).clamp(0,1)
                point,field=net(image(0),image(mid),image(n))
                core_idx=idx[:12];cf=flip[:12]
                real=loss_for(point[:12],data['masks'][core_idx,0,cf],data['offsets'][core_idx,0,cf],data['background'][core_idx,cf])
                rf=flip[12:].bool()
                def orient(x):
                    return torch.where(rf.reshape(-1,*([1]*(x.ndim-1))),x.flip([-1]),x)
                labels=orient(regions[which]);off=orient(centers[which]).clone()
                off[:,1]=torch.where(rf[:,None,None],.5-off[:,1],off[:,1])
                stock=object_loss(point[12:],labels,off,True)
                targets=orient(target[which]);mass=orient(weight[which])
                begin=0 if arm=='aligned' else 2
                vec=targets[:,begin:begin+2].clone()
                vec[:,1]=torch.where(rf[:,None,None],-vec[:,1],vec[:,1])
                rich=vote_loss(field[12:],vec,targets[:,4],mass)
                opt.zero_grad();(.5*(real+stock+rich)).backward();opt.step()
                progress+=1
                if step%200==0:print('operator_step',progress,flush=True)
                if step in (2400,9600):torch.save(net.state_dict(),output/f'{seed}-{arm}-{step}.pt')


if __name__=='__main__':
    fit(*map(Path,sys.argv[1:]))
