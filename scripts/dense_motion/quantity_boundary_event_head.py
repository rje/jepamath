"""Distinguish camera-boundary events from motion that stays in view."""
from pathlib import Path
import argparse
import numpy as np,torch
from torch import nn
from torch.nn import functional as F
from dense_motion.quantity_sweep_student import SweepReader
class EventHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers=nn.Sequential(nn.Conv2d(48,32,3,padding=1),nn.GroupNorm(4,32),nn.SiLU(),nn.Conv2d(32,1,1))
    def forward(self,z):return self.layers(z)[:,0]
@torch.no_grad()
def represent(net,x):
    z=net.encoder(x.flatten(1,2))
    for layer in net.context:z=z+layer(z)
    return z
def selected(scores,points):
    cells=(points/8).floor().long()
    return scores[torch.arange(len(points),device=points.device),cells[:,1].clamp(0,scores.size(1)-1),cells[:,0].clamp(0,scores.size(2)-1)]
@torch.no_grad()
def cache(net,movies,device):
    # Positive and both internal motion marks lie in the last frame.
    flat=movies.reshape(-1,*movies.shape[2:])
    pieces=[]
    for start in range(0,len(flat),16):
        x=torch.as_tensor(flat[start:start+16],device=device).permute(0,1,4,2,3).float()/127.5-1
        pieces.append(represent(net,x.flip((1,))))
    absent=[]
    for start in range(0,len(movies),16):
        x=torch.as_tensor(movies[start:start+16,0],device=device).permute(0,1,4,2,3).float()/127.5-1
        absent.append(represent(net,x))
    return torch.cat(pieces).reshape(len(movies),3,*pieces[0].shape[1:]),torch.cat(absent)
def fit(folder,dest,steps=300,device='cuda'):
    dest.mkdir(exist_ok=True,parents=True)
    with np.load(folder/'fit.npz') as z:movies=z['rgb'];marks=torch.tensor(z['marks'],device=device)
    for s in (0,1):
        net=SweepReader().to(device).eval()
        net.load_state_dict(torch.load(folder/f'{s}-edge.pt',weights_only=True,map_location='cpu'))
        full,empty=cache(net,movies,device)
        for j,arm in enumerate(('boundary','permuted')):
            rng=np.random.default_rng(384505+s);torch.manual_seed(781+s)
            head=EventHead().to(device);optimizer=torch.optim.AdamW(head.parameters(),lr=.001,weight_decay=.004)
            schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,steps,eta_min=.0001)
            swapped=np.zeros(len(movies),bool)
            shuffled=np.random.default_rng(19825+s).permutation(len(swapped))[:len(swapped)//2]
            if arm=='permuted':swapped[shuffled]=True
            for t in range(steps):
                ids=rng.choice(len(movies),size=min(16,len(movies)),replace=False)
                vals=selected(head(full[ids].flatten(0,1)),marks[ids].flatten(0,1)).view(-1,3)
                empty_logits=selected(head(empty[ids]),marks[ids,0])
                signs=torch.tensor(np.where(swapped[ids],-1.,1.),device=device,dtype=vals.dtype)
                loss=F.softplus(-signs*vals[:,0]).mean()+F.softplus(signs[:,None]*vals[:,1:]).mean()+.4*F.softplus(empty_logits).mean()
                optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step();schedule.step()
                if (t+1)%50==0:print('operator_step',(2*s+j)*steps+t+1,'loss',float(loss.detach()),flush=True)
            torch.save(head.cpu().state_dict(),dest/f'{s}-{arm}.pt')
if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('folder',type=Path);cli.add_argument('dest',type=Path);args=cli.parse_args();fit(args.folder,args.dest)
