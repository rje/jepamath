"""Learn visible endpoints of frame crossings with RGB-derived sparse marks."""
import argparse
from pathlib import Path
import numpy as np
import torch
from dense_motion.quantity_camera_motion_anchors import SweepReader, camera_loss, at_cells
from dense_motion.quantity_cross_paint_motion import objective

def edge_loss(output, marks, visible):
    from torch.nn import functional as F
    values, offsets = at_cells(output, marks[:, None].expand(-1, 2, -1))
    index = torch.arange(len(marks), device=marks.device)
    positive = values[index, visible]
    empty = values[index, 1-visible]
    return (F.softplus(-positive[:, 1]).mean() + F.softplus(empty[:, 1]).mean()
            + .5 * F.smooth_l1_loss(positive[:, 2:4].sigmoid(), offsets[index, visible], beta=.15))

def load_images(folder, name, device):
    with np.load(folder/name) as data:
        return torch.from_numpy(data['rgb']).to(device)

def fit(folder, dest, steps=300, device='cuda'):
    dest.mkdir(parents=True,exist_ok=True)
    with np.load(folder/'fit.npz') as data:
        sim_points=torch.from_numpy(data['points']).to(device)
        counts=data['count']
    with np.load(folder/'camera.npz') as data:
        camera_points=torch.from_numpy(data['targets']).to(device)
        kinds,sources=data['kind'],data['source']
    with np.load(folder/'rolling.npz') as data:
        rolling_points=torch.from_numpy(data['points']).to(device)
        valid_np=data['valid']
        rolling_valid=torch.from_numpy(valid_np).to(device)
    sim,camera,rolling=(load_images(folder,name,device) for name in ('fit.npz','camera.npz','rolling.npz'))
    edge = load_images(folder, 'edge.npz', device)
    with np.load(folder/'edge.npz') as data:
        edge_points = torch.from_numpy(data['marks']).to(device)
    visible = torch.tensor([1, 1, 0, 0], device=device)
    sim_bins=[np.flatnonzero(counts==n) for n in range(3)]
    rolling_bins=[np.flatnonzero(valid_np[:,0]==moving) for moving in (True,False)]
    camera_bins=[[np.flatnonzero((sources==s)&(kinds==kind)) for s in np.unique(sources[kinds==kind])] for kind in (True,False)]
    for seed in (0,1):
        for arm_index,arm in enumerate(('edge','control')):
            rng=np.random.default_rng(76219+seed)
            torch.manual_seed(590+seed)
            model=SweepReader().to(device)
            model.load_state_dict(torch.load(folder/f'{seed}-rolling.pt',weights_only=True,map_location='cpu'))
            optimizer=torch.optim.AdamW(model.parameters(),lr=.00012,weight_decay=.002)
            schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,steps,eta_min=.00002)
            for step in range(steps):
                sim_ids=np.concatenate([rng.choice(pool,2) for pool in sim_bins])
                camera_ids=[rng.choice(pool[index]) for pool,number in zip(camera_bins,(4,2)) for index in rng.integers(len(pool),size=number)]
                rolling_ids=np.concatenate([rng.choice(pool,2) for pool in rolling_bins])
                edge_ids=rng.choice(len(edge),4,replace=False)
                movies=edge[edge_ids]
                edge_batch=torch.cat([movies[:2],movies[2:].flip((1,))])
                batch=torch.cat([sim[sim_ids,rng.integers(4,size=6)],camera[camera_ids],rolling[rolling_ids],edge_batch])
                rgb=batch.permute(0,1,4,2,3).float()/127.5-1
                marks=[sim_points[sim_ids].clone(),camera_points[camera_ids].clone(),rolling_points[rolling_ids].clone(),edge_points[edge_ids].clone()]
                valid=torch.arange(marks[0].shape[2],device=device)[None,:]<torch.as_tensor(counts[sim_ids],device=device)[:,None]
                for axis,dimension,size in ((0,-1,320),(1,-2,180)):
                    if rng.integers(2):
                        rgb=rgb.flip((dimension,))
                        for points in marks:points[...,axis]=size-1-points[...,axis]
                out=model(rgb)
                sim_loss=objective(out[:6],marks[0],valid)
                anchor_loss=camera_loss(out[6:12],marks[1],4)
                ball_loss=objective(out[12:16],marks[2],rolling_valid[rolling_ids])
                loss=sim_loss+.6*anchor_loss+ .7*ball_loss
                if arm=='edge':
                    loss=loss+.6*edge_loss(out[16:],marks[3],visible)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                schedule.step()
                if (step+1)%50==0:print('operator_step',(2*seed+arm_index)*steps+step+1,'loss',float(loss.detach()),flush=True)
            torch.save(model.cpu().state_dict(),dest/f'{seed}-{arm}.pt')

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('folder',type=Path)
    cli.add_argument('dest',type=Path)
    args=cli.parse_args()
    fit(args.folder,args.dest)
