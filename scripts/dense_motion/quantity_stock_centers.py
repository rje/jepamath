"""Fit visible object centers to a single occupied box using separate filmed insertions."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def network():
    layers=[]
    for j,d in enumerate((1,2,4,2,1)):
        layers.append(nn.Conv2d(7 if j==0 else 20,1 if j==4 else 20,3,padding=d,dilation=d))
        if j<4:layers.append(nn.GELU())
    return nn.Sequential(*layers)


def inputs(rgb,mask):
    # Per-frame contrast uses that occupied image alone.
    median=np.median(rgb[:,mask],axis=1).astype(np.uint8)
    return median


def transform(rgb,mask,median):
    x=rgb.float().permute(0,3,1,2)/255
    keep=mask[:,None].float()
    contrast=x-median.float()[:,:,None,None]/255
    return torch.cat((x*keep,contrast*keep,keep),dim=1)


def read(root):
    rows=json.loads((root/'panel.json').read_text());batch=[]
    for row in rows:
        p=root/row['file']
        assert hashlib.sha256(p.read_bytes()).hexdigest()==row['sha256']
        with np.load(p) as z:batch.append({k:z[k] for k in ('rgb','box','centers','valid')})
    assert len(batch)==512 and all(r['cell']==j//256 for j,r in enumerate(rows))
    shapes=np.array([a['box'].shape for a in batch]);h,w=shapes.max(0)
    rgb=np.zeros((len(batch),17,h,w,3),dtype=np.uint8);mask=np.zeros((len(batch),h,w),dtype=bool)
    median=[];centers=[];valid=[]
    for j,a in enumerate(batch):
        y,x=shapes[j];rgb[j,:,:y,:x]=a['rgb'];mask[j,:y,:x]=a['box']
        median.append(inputs(a['rgb'],a['box']));centers.append(a['centers']);valid.append(a['valid'])
    return [torch.as_tensor(np.asarray(v),device='cuda') for v in (rgb,mask,median,centers,valid,shapes)]


def resize_lesson(rgb, mask, valid, centers, scale):
    h,w = mask.shape[-2:]
    size = (round(h*scale), round(w*scale))
    color = F.interpolate(rgb.permute(0,3,1,2).float(), size=size, mode='bilinear', align_corners=False)
    mask = F.interpolate(mask[:,None].float(), size=size, mode='nearest-exact')[:,0].bool()
    valid = F.interpolate(valid[:,None].float(), size=size, mode='nearest-exact')[:,0].bool()
    ratio = centers.new_tensor([size[0]/h, size[1]/w])
    centers = (centers+.5)*ratio-.5
    return color.round().byte().permute(0,2,3,1), mask, valid, centers


def fit(data,seed,shuffled,destination,scale_views=False):
    rgb,mask,median,centers,valid,shapes=data;batch=24
    torch.manual_seed(8490+seed);net=network().cuda()
    rng=torch.Generator(device='cuda').manual_seed(82119+seed)
    optim=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.001)
    h,w=mask.shape[1:];yy,xx=torch.meshgrid(torch.arange(h,device='cuda'),torch.arange(w,device='cuda'),indexing='ij')
    for step in range(3000):
        layout=torch.randint(512,(batch,),device='cuda',generator=rng)
        role=torch.randint(17,(batch,),device='cuda',generator=rng)
        shift=torch.randint(1,256,(batch,),device='cuda',generator=rng)
        other=(layout//256)*256+(layout+shift)%256 if shuffled else layout
        c=centers[other,role].float();present=(c[:,:,0]>=0)
        c=c*(shapes[layout,None,:]-1)/(shapes[other,None,:]-1)
        image,box=rgb[layout,role],mask[layout]
        valid_pixels=box&valid[other,role,None,None]
        gy,gx=yy,xx
        scale=(.70,.85,1.,1.15,1.35)[step%5] if scale_views else 1.
        if scale!=1.:
            image,box,valid_pixels,c=resize_lesson(image,box,valid_pixels,c,scale)
            gy,gx=torch.meshgrid(torch.arange(box.shape[-2],device='cuda'),torch.arange(box.shape[-1],device='cuda'),indexing='ij')
        d=(gy-c[:,:,0,None,None]).square()+(gx-c[:,:,1,None,None]).square()
        target=(torch.exp(-d/(2*1.5**2))*present[:,:,None,None]).amax(1)
        initial=transform(image,box,median[layout,role])
        logit=net(initial)[:,0]
        loss=((1+12*target)*F.binary_cross_entropy_with_logits(logit,target,reduction='none')*valid_pixels).sum()/valid_pixels.sum().clamp_min(1)
        optim.zero_grad();loss.backward();optim.step()
        if step==2199:
            for group in optim.param_groups:group['lr']=.0003
        if (step+1)%500==0:print('stock_step',seed*6000+int(shuffled)*3000+step+1,flush=True)
    tmp=destination.with_suffix('.tmp');torch.save(net.cpu().state_dict(),tmp);tmp.replace(destination)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('data',type=Path);p.add_argument('out',type=Path);p.add_argument('--scale-views',action='store_true');a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True);data=read(a.data)
    for seed in (0,1):
        for arm in ('paired','shuffled'):
            path=a.out/f'{arm}{seed}.pt'
            if path.exists():network().load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
            else:fit(data,seed,arm=='shuffled',path,a.scale_views)
