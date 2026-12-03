from argparse import ArgumentParser
from pathlib import Path
import numpy as np
import torch
from dense_motion.quantity_real_background_interventions import Presence,SweepReader,features,loss_for_centers

def minibatch(data,ids,rng,whole):
    pieces=data['photos'][ids].copy()
    marks=data['marks'][ids].copy()
    for j in range(4):
        for axis,dim,extent in ((0,2,160),(1,1,90)):
            if rng.integers(2):
                pieces[:,j]=np.flip(pieces[:,j],dim)
                valid=marks[:,j,:,0]>=0
                v=marks[:,j,:,axis]
                v[valid]=extent-1-v[valid]
    if whole:
        b=len(pieces)
        imgs=pieces.reshape(b,2,2,90,160,3).transpose(0,1,3,2,4,5).reshape(b,180,320,3)
        for j in range(4):
            pos=marks[:,j];valid=pos[:,:,0]>=0
            pos[valid]+=np.array([160*(j%2),90*(j//2)])
        return imgs,marks.reshape(b,8,2)
    return pieces.reshape(-1,90,160,3),marks.reshape(-1,2,2)

def fit(folder,dest,steps=300,device='cuda'):
    with np.load(folder/'fit.npz') as file:data={k:file[k] for k in ('photos','marks','cards')}
    dest.mkdir(exist_ok=True,parents=True)
    for s in (0,1):
        body=SweepReader().to(device).eval()
        body.load_state_dict(torch.load(folder/f'{s}-edge.pt',map_location='cpu',weights_only=True))
        body.requires_grad_(False)
        for ai,arm in enumerate(('single','whole')):
            rng=np.random.default_rng(98166+s);torch.manual_seed(86231+s)
            head=Presence(body).to(device)
            head.load_state_dict(torch.load(folder/f'{s}-photo.pt',map_location='cpu',weights_only=True))
            opt=torch.optim.AdamW(head.parameters(),lr=.00045,weight_decay=.003)
            decay=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00006)
            for step in range(steps):
                ids=data['cards'][rng.integers(len(data['cards']),size=6)]
                ims,truth=minibatch(data,ids,rng,arm=='whole')
                with torch.no_grad():embed=features(body,torch.as_tensor(ims,device=device))
                loss=loss_for_centers(head(embed),torch.as_tensor(truth,device=device))
                opt.zero_grad(set_to_none=True);loss.backward();opt.step();decay.step()
                if (step+1)%25==0:print('operator_step',(2*s+ai)*steps+step+1,'loss',float(loss.detach()),flush=True)
            torch.save(head.cpu().state_dict(),dest/f'{s}-{arm}.pt')
if __name__=='__main__':
    cli=ArgumentParser();cli.add_argument('folder',type=Path);cli.add_argument('dest',type=Path)
    args=cli.parse_args();fit(args.folder,args.dest)
