"""Match ordinary and composited exposure, with or without the cross-scale unit constraint."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from dense_motion.quantity_scene_stock import StockReader
from dense_motion.quantity_complete_panels import small


def grid(tiles):
    # Batch, four panels, channels, height, width -> full photographic canvases.
    b,_,c,h,w=tiles.shape
    return tiles.reshape(b,2,2,c,h,w).permute(0,3,1,4,2,5).reshape(b,c,2*h,2*w)


def draw(scenes,mini,rng):
    b=8
    src=rng.integers(len(mini),size=(b,4));k=rng.integers(4,size=(b,4))
    batch=np.arange(b);site=rng.integers(4,size=b)
    inc=k.copy();inc[batch,site]+=1
    before,after,empty=[grid(mini[src,idx]) for idx in (k,inc,0)]
    source=src[batch,site];stock=rng.integers(1,11,size=b)
    second=rng.integers(len(mini),size=(b,4));second[batch,site]=source
    only=np.zeros((b,4),int);only[batch,site]=stock
    alone=grid(mini[src,only]);other=grid(mini[second,only]);other_empty=grid(mini[second,0])
    if rng.integers(2):large,large_empty=scenes[source,stock],scenes[source,0]
    else:
        large,large_empty=[mini[source,i].repeat_interleave(2,-2).repeat_interleave(2,-1) for i in (stock,0)]
    return (before,after,empty,alone,other,other_empty,large,large_empty)


def replay(net,scenes,rng,first,last,layout=None):
    frames=scenes[int(rng.integers(len(scenes))) if layout is None else layout]
    if rng.integers(2):frames=frames.flip([-1])
    frames=(frames*float(rng.uniform(.9,1.1))).clamp(0,1)
    inputs=frames.flatten(0,1)
    value=net(inputs,frames[:,:1].expand_as(frames).reshape_as(inputs)).reshape(2,11)
    stock=value-value[:,:1]
    return (stock.diff()-1).square().mean()+.25*(((stock[:,last]-stock[:,first])-(last-first)).square().mean()+(stock[0]-stock[1]).square().mean())


def fit(folder,out):
    path=folder/'teaching.npz'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==Path(__file__).with_name('scene-stock-source.sha256').read_text().strip()
    with np.load(path) as f:arr=f['scenes']
    small_arr=np.stack([small(x) for x in arr.reshape(-1,96,128,3)]).reshape(14,11,48,64,3)
    scenes=torch.from_numpy(arr).cuda().permute(0,1,2,5,3,4).float()/255
    mini=torch.from_numpy(small_arr).cuda().permute(0,1,4,2,3).float()/255
    first,last=torch.triu_indices(11,11,offset=2,device='cuda')
    out.mkdir(exist_ok=True,parents=True);log=[]
    for seed in (0,1):
        for a,arm in enumerate(('conserve','control')):
            net=StockReader().cuda()
            net.load_state_dict(torch.load(folder/f'{seed}-aligned.pt',map_location='cpu',weights_only=True))
            opt=torch.optim.AdamW(net.parameters(),lr=.0001,weight_decay=.0001)
            rng=np.random.default_rng(16320+seed);progress=[]
            for step in range(1,2001):
                raw=replay(net,scenes,rng,first,last)
                before,after,bg,alone,other,bg2,large,lbg=draw(scenes.flatten(0,1),mini,rng)
                x=torch.cat([before,after,bg,alone,other,bg2,large,lbg])
                ref=torch.cat([bg,bg,bg,bg,bg2,bg2,lbg,lbg])
                v0,v1,z1,sm,sm2,z2,lg,z3=net(x,ref).chunk(8)
                change=(v1-v0-1).square().mean()
                backdrop=((sm-z1)-(sm2-z2)).square().mean()
                scale=((lg-z3)-(sm-z1)).square().mean()
                loss=raw+change+backdrop+(1-a)*scale
                opt.zero_grad(set_to_none=True);loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),10);opt.step()
                if step%250==0:
                    assert torch.isfinite(loss)
                    progress.append([step,*[float(v.detach()) for v in (raw,change,backdrop,scale)]])
                    print('operator_step',(2*seed+a)*2000+step,progress[-1],flush=True)
            torch.save(net.cpu().state_dict(),out/f'{seed}-{arm}.pt')
            log.append(dict(arm=arm,seed=seed,progress=progress))
    (out/'fit.json').write_text(json.dumps(log,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('data',type=Path);p.add_argument('--out',required=True,type=Path)
    a=p.parse_args();fit(a.data,a.out)
