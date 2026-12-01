"""Learn whether coherent local visual evidence constitutes a carried load."""
import argparse
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ARMS=('paired','shuffled','clock')


def clock_features(x):
    t=torch.linspace(-1,1,x.shape[-2],device=x.device,dtype=x.dtype)
    columns=[t]
    for f in (1,2,3,4,5,6):
        columns.extend([torch.sin(t*f*torch.pi),torch.cos(t*f*torch.pi)])
    return torch.stack(columns,-1).expand_as(x)


class EpisodeReader(nn.Module):
    def __init__(self,channels=13):
        super().__init__()
        self.register_buffer('center',torch.zeros(channels))
        self.register_buffer('scale',torch.ones(channels))
        self.network=nn.Sequential(nn.Conv1d(channels,48,5,padding=2), nn.GELU(),
                                   nn.Conv1d(48,32,5,padding=2), nn.GELU(), nn.Conv1d(32,1,1))

    def forward(self,x):
        return self.network(((x-self.center)/self.scale).transpose(1,2)).squeeze(1)


def fit(x,visible,seed,index,destination):
    if ARMS[index]=='clock':x=clock_features(x)
    torch.manual_seed(91251+seed)
    net=EpisodeReader().to(x.device)
    all_frames=x.reshape(-1,x.shape[-1])
    net.center.copy_(all_frames.mean(0));net.scale.copy_(all_frames.std(0).clamp_min(.03))
    optim=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.001)
    gen=torch.Generator(device=x.device).manual_seed(5306+seed)
    history=torch.arange(4,device=x.device)
    for step in range(3000):
        layout=torch.randint(len(x),(32,),generator=gen,device=x.device)
        size=torch.randint(3,(32,),generator=gen,device=x.device)
        flip=torch.randint(4,(32,1),generator=gen,device=x.device)
        target=visible[layout,size]
        if ARMS[index]=='shuffled':
            mapping=history[None,:]^flip
            target=target.gather(1,mapping[:,:,None].expand_as(target))
        logits=net(x[layout,size].flatten(0,1))
        loss=F.binary_cross_entropy_with_logits(logits,target.flatten(0,1).float())
        optim.zero_grad();loss.backward();optim.step()
        if step==2199:
            for group in optim.param_groups:group['lr']=.0003
        if (step+1)%500==0:
            print('episode_step',seed*9000+index*3000+step+1,flush=True)
    temp=destination.with_suffix('.tmp')
    torch.save(net.cpu().state_dict(),temp);temp.replace(destination)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('training',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    with np.load(a.training) as z:
        x=torch.tensor(z['x'],device='cuda');y=torch.tensor(z['visible'],device='cuda')
        assert x.shape==(64,2,3,4,51,13) and y.shape==(64,3,4,51)
    for seed in (0,1):
        for index,arm in enumerate(ARMS):
            path=a.output/f'{arm}{seed}.pt'
            if path.exists():
                restored=EpisodeReader();restored.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
            else:fit(x[:,seed],y,seed,index,path)
