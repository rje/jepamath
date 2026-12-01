"""Calibrate cargo confidence jointly on size-varying deliveries and ordinary signed transfers."""
from argparse import ArgumentParser
from pathlib import Path
import json
import numpy as np
import torch
from torch.nn import functional as F
from dense_motion.quantity_cargo_episode_fit import ARMS, EpisodeReader, clock_features


def fit(wide, small, seed, index, directory):
    arm = ARMS[index]
    x_old, y_old = small
    x_new, y_new = wide
    if arm == 'clock':
        x_old, x_new = clock_features(x_old), clock_features(x_new)
    torch.manual_seed(91251+seed)
    net = EpisodeReader().cuda()
    normal = x_old.reshape(-1,x_old.shape[-1])
    net.center.copy_(normal.mean(0))
    net.scale.copy_(normal.std(0).clamp_min(.03))
    optimizer = torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.001)
    draws = torch.Generator(device='cuda').manual_seed(5306+seed)
    histories = torch.arange(4,device='cuda')
    for step in range(3000):
        old_rows = torch.randint(len(x_old),(16,),generator=draws,device='cuda')
        sizes = torch.randint(3,(16,),generator=draws,device='cuda')
        new_rows = torch.randint(len(x_new),(16,),generator=draws,device='cuda')
        old_flips = torch.randint(4,(16,1),generator=draws,device='cuda')
        route_flips = torch.randint(2,(16,2),generator=draws,device='cuda').repeat_interleave(2,dim=1)
        ys = y_old[old_rows,sizes]
        yn = y_new[new_rows]
        if arm=='shuffled':
            ys = ys.gather(1,(histories^old_flips)[:,:,None].expand_as(ys))
            yn = yn.gather(1,(histories^route_flips)[:,:,None].expand_as(yn))
        loss_old = F.binary_cross_entropy_with_logits(net(x_old[old_rows,sizes].flatten(0,1)),ys.flatten(0,1).float())
        loss_new = F.binary_cross_entropy_with_logits(net(x_new[new_rows].flatten(0,1)),yn.flatten(0,1).float())
        loss = (loss_old+loss_new)*.5
        optimizer.zero_grad();loss.backward();optimizer.step()
        if step==2199:
            for g in optimizer.param_groups:g['lr']=.0003
        if (step+1)%500==0:
            print('episode_step',seed*9000+index*3000+step+1,flush=True)
    torch.save(net.cpu().state_dict(),directory/f'{arm}{seed}.pt')


def main():
    p=ArgumentParser()
    for k in ('original','ordinary','output'):p.add_argument(k,type=Path)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    with np.load(a.original) as old, np.load(a.ordinary) as new:
        assert old['x'].shape==(64,2,3,4,51,13) and new['raw'].shape==(1024,2,4,27,13)
        xs=torch.tensor(old['x'],device='cuda');ys=torch.tensor(old['visible'],device='cuda')
        xn=torch.tensor(new['raw'],device='cuda');yn=torch.tensor(new['visible'],device='cuda')
    for seed in (0,1):
        for idx in range(len(ARMS)):
            fit((xn[:,seed],yn),(xs[:,seed],ys),seed,idx,a.output)
    (a.output/'fit.json').write_text(json.dumps(dict(steps=3000,sources=['size','signed'],seeds=2,arms=ARMS))+'\n')
if __name__=='__main__':
    main()
