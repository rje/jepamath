"""Fit one camera-based density change and replay old simulated visual units."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from dense_motion.quantity_density_fit import network
from dense_motion.quantity_thin_unit_fit import source


def fit(folder,out):
    path=folder/'real-crops.npz'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==Path(__file__).with_name('real-insertions.sha256').read_text().strip()
    with np.load(path) as f:
        data={arm:torch.as_tensor(f[arm],device='cuda').float() for arm in f.files}
    replay=source(folder,'contexts.npz','high-stock-inputs.sha256')
    out.mkdir(exist_ok=True,parents=True)
    axis=torch.arange(32,device='cuda')
    yy,xx=torch.meshgrid(axis,axis,indexing='ij')
    family=torch.arange(24,device='cuda')%2
    history=[]
    for seed in (0,1):
        for a,arm in enumerate(('paired','shuffled')):
            net=network().cuda()
            net.load_state_dict(torch.load(folder/f'{seed}-context.pt',map_location='cpu',weights_only=True))
            opt=torch.optim.Adam(net.parameters(),lr=.0002)
            rng=torch.Generator(device='cuda').manual_seed(10100+seed)
            for step in range(1,1001):
                real=data[arm][torch.randint(len(data[arm]),(24,),generator=rng,device='cuda')]
                idx=torch.randint(768,(24,),generator=rng,device='cuda')
                full=((torch.arange(24,device='cuda')//2+step)%2==0)[:,None,None]
                def old(key):return replay[key][family,idx]
                more=torch.cat([real[:,1],torch.where(full,old('before'),old('patches'))])
                fewer=torch.cat([real[:,0],torch.where(full,old('after'),0.)])
                center=torch.cat([torch.full((24,2),16.,device='cuda'),old('centers')])
                dist=(yy-center[:,0,None,None]).square()+(xx-center[:,1,None,None]).square()
                target=(-dist/(2*1.5**2)).exp()
                larger,smaller=net(torch.cat([more,fewer])[:,None]/48).square()[:,0].chunk(2)
                delta=larger-smaller
                loss=((delta-target).square().sum((1,2))/target.square().sum((1,2))).mean()
                loss+=.2*(delta.sum((1,2))/target.sum((1,2))-1).square().mean()
                opt.zero_grad(set_to_none=True);loss.backward();opt.step()
                if step%250==0:
                    assert torch.isfinite(loss)
                    print('operator_step',(seed*2+a)*1000+step,float(loss.detach()),flush=True)
            torch.save(net.cpu().state_dict(),out/f'{seed}-{arm}.pt')
            history.append(dict(seed=seed,arm=arm,steps=step,loss=float(loss.detach())))
    (out/'fit.json').write_text(json.dumps(history,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('data',type=Path);p.add_argument('--out',required=True,type=Path)
    a=p.parse_args();fit(a.data,a.out)
