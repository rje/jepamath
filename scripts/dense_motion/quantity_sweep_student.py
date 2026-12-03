"""Learn the locations and correspondence of moving blocks from intervention-marked films."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ARMS = ('paired', 'permuted', 'opening')

class SweepReader(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(15, 32, 5, 2, 2), nn.GroupNorm(4, 32), nn.SiLU(),
            nn.Conv2d(32, 48, 3, 2, 1), nn.GroupNorm(6, 48), nn.SiLU())
        self.context = nn.ModuleList(nn.Sequential(
            nn.Conv2d(48, 48, 3, padding=d, dilation=d), nn.GroupNorm(6, 48), nn.SiLU())
            for d in (1, 2, 4, 8))
        # Object and movement logits; subcell xy, travel xy, identity embedding.
        self.readout = nn.Conv2d(48, 22, 1)
        with torch.no_grad():
            self.readout.bias[:2].fill_(-3.)

    def forward(self, movie):
        both = torch.cat((movie, movie.flip((1,))), dim=0)
        z = self.encoder(both.flatten(1, 2))
        for layer in self.context:
            z = z + layer(z)
        return torch.stack(self.readout(z).chunk(2), dim=1)

def permutations(episodes):
    perms=[]
    for e in episodes:
        key='/'.join(map(str,e))
        order=sorted(range(8),key=lambda i:sha256(f'sweep-ownership/{key}/{i}'.encode()).digest())
        perm=np.arange(8)
        perm[order]=np.roll(order,1)
        perms.append(perm)
    return np.asarray(perms)

def targets(marks):
    return torch.linalg.vector_norm(marks[:,1]-marks[:,0],dim=-1)>12

def dense_loss(logits, positive):
    # Omit immediate neighbors from the hard-negative pool while supervising exact cells.
    nearby=F.max_pool2d(positive.float()[:,None],3,1,1)[:,0].bool()
    pos=F.softplus(-logits[positive]).sum()
    neg=F.softplus(logits).masked_fill(nearby,0).flatten(1).topk(24,dim=1).values.mean()
    return pos/positive.sum().clamp_min(1)+neg

def objective(out, marks, motion_targets=None):
    batch,_,channels,h,w=out.shape
    native=marks/8
    cell=native.floor().long()
    ix=cell[...,1].clamp(0,h-1)*w+cell[...,0].clamp(0,w-1)
    selected=out.flatten(-2).gather(-1,ix[:,:,None].expand(-1,-1,channels,-1)).transpose(2,3)
    move=targets(marks)
    mask=torch.zeros(batch,2,h*w,device=out.device,dtype=torch.bool)
    mask.scatter_(2,ix,True)
    motion_hits=torch.zeros_like(mask,dtype=torch.int32)
    # Repeated cells from two touching objects can only express one detection.
    active = move if motion_targets is None else motion_targets
    motion_hits.scatter_add_(2,ix,active[:,None].expand(-1,2,-1).int())
    motion_mask=motion_hits>0
    obj=dense_loss(out[:,:,0].flatten(0,1),mask.reshape(-1,h,w))
    moving=dense_loss(out[:,:,1].flatten(0,1),motion_mask.reshape(-1,h,w))
    fine=F.smooth_l1_loss(selected[...,2:4].sigmoid(),native-cell,beta=.15)
    delta=(marks.flip((1,))-marks)/160
    travel=F.smooth_l1_loss(selected[...,4:6],delta,reduction='none',beta=.05).mean(-1)
    travel=(travel*move[:,None]).sum()/(2*move.sum()).clamp_min(1)
    feature=F.normalize(selected[...,6:],dim=-1)
    sim=feature[:,0]@feature[:,1].transpose(1,2)*8
    label=torch.arange(ix.shape[-1],device=out.device).expand(batch,-1).reshape(-1)
    link=(F.cross_entropy(sim.flatten(0,1),label)+F.cross_entropy(sim.transpose(1,2).flatten(0,1),label))*.5
    return moving+.45*obj+.5*fine+2*travel+.35*link

def fit(path, output, steps=700, device='cuda'):
    output.mkdir(parents=True,exist_ok=True)
    data=np.load(path/'training.npz')
    rgb=torch.from_numpy(data['rgb']).to(device).permute(0,1,4,2,3)
    native=np.asarray(data['marks'])
    perm=permutations(data['episode']);alter=native.copy()
    alter[:,1]=native[np.arange(len(native))[:,None],1,perm]
    original=np.linalg.norm(native[:,0]-native[:,1],axis=-1)>12
    scramble=np.linalg.norm(alter[:,0]-alter[:,1],axis=-1)>12
    summary=dict(n=len(native),original_movers=int(original.sum()),permuted_movers=int(scramble.sum()),spurious=int((~original & scramble).sum()))
    (output/'target-audit.json').write_text(json.dumps(summary))
    for seed in (0,1):
        for ai,arm in enumerate(ARMS):
            marks=torch.from_numpy(alter if arm=='permuted' else native).to(device)
            train_one(rgb,marks,output,steps,device,seed,arm,seed*len(ARMS)+ai)

def train_one(rgb,marks,output,steps,device,seed,arm,run_index):
    torch.manual_seed(seed+455);rng=np.random.default_rng(seed+873)
    net=SweepReader().to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.002)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00018)
    for step in range(steps):
        idx=rng.integers(len(marks),size=12)
        x=rgb[idx].float()/127.5-1;p=marks[idx].clone()
        if arm=='opening':x=x[:,:1].expand_as(x)
        for axis,dim,size in [(0,-1,320),(1,-2,180)]:
            if rng.integers(2):
                x=x.flip((dim,));p[...,axis]=size-1-p[...,axis]
        gain=torch.as_tensor(rng.uniform(.87,1.13,(len(idx),1,3,1,1)),device=device,dtype=x.dtype)
        bias=torch.as_tensor(rng.uniform(-.07,.07,(len(idx),1,3,1,1)),device=device,dtype=x.dtype)
        loss=objective(net((x*gain+bias).clamp(-1,1)),p)
        opt.zero_grad(set_to_none=True);loss.backward();opt.step();sched.step()
        if (step+1)%50==0 or step+1==steps:
            print('sweep_step',run_index*steps+step+1,'loss',float(loss.detach()),flush=True)
    torch.save(net.cpu().state_dict(),output/f'{seed}-{arm}.pt')

def fit_parking(path,output,steps):
    output.mkdir(parents=True,exist_ok=True)
    for ai,arm in enumerate(('parked','mixed')):
        with np.load(path/(arm+'.npz')) as data:
            rgb=torch.from_numpy(data['rgb']).to('cuda').permute(0,1,4,2,3)
            marks=torch.from_numpy(data['marks']).to('cuda')
        for seed in (0,1):
            train_one(rgb,marks,output,steps,'cuda',seed,arm,ai*2+seed)
        del rgb,marks

if __name__=='__main__':
    p=ArgumentParser();p.add_argument('data',type=Path);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--steps',type=int,default=700);p.add_argument('--parking',action='store_true')
    a=p.parse_args()
    if a.parking:fit_parking(a.data,a.out,a.steps)
    else:fit(a.data,a.out,a.steps)
