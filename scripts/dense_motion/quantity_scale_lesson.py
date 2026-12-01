"""Preserve the value of a physical removal when resizing its image."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from dense_motion.quantity_density_fit import network

MASS=2*np.pi*1.5**2


def resize(x,centers,scales):
    # Pixel centers range from 0 through 31; affine_grid uses normalized coordinates.
    theta=x.new_zeros((len(x),2,3));theta[:,0,0]=1/scales;theta[:,1,1]=1/scales
    grid=F.affine_grid(theta,x.shape,align_corners=False)
    view=F.grid_sample(x,grid,align_corners=False)
    return view,15.5+(centers-15.5)*scales[:,None]


@torch.inference_mode()
def diagnose(home):
    torch.set_num_threads(1)
    src=home/'quantity-mixed-density'
    with np.load(src/'upload/patches.npz') as z:
        data=torch.tensor(z['patches'],dtype=torch.float32)[:,:,None]/48
        centers=torch.tensor(z['centers'])
    all_rows=[]
    for seed in range(2):
        net=network().eval();net.load_state_dict(torch.load(src/'results'/f'{seed}-mixed.pt',weights_only=True,map_location='cpu'))
        axes=[]
        for x,cc in zip(data,centers):
            rows=[]
            for scale in (.65,1.,1.2):
                view,_=resize(x,cc,torch.full((len(x),),scale))
                values=torch.cat([net(b).square().sum((1,2,3))/MASS for b in view.split(48)])
                rows.append(float(values.mean()))
            axes.append(rows)
        all_rows.append(axes)
    m=np.array(all_rows);drop=m[:,:,1]-m[:,:,0]
    out=home/'quantity-scale-density';out.mkdir(exist_ok=True)
    d=dict(qualified=bool((drop>=.15).all()),scales=[.65,1,1.20],axes='seed, setting (cylinder/tile), scale',
           mean_unit=all_rows,drop=drop.tolist())
    (out/'source-check.json').write_text(json.dumps(d,indent=2)+'\n')
    print(d)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path)
    diagnose(p.parse_args().home.resolve())
