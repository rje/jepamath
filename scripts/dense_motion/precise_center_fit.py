"""Predict a local cap coordinate from its ordinary two-image crop and proposed region."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from dense_motion.binding_curves_fit import save
from dense_motion.direction_curriculum_fit import verify


class LocalCenter(nn.Module):
    def __init__(self):
        super().__init__()
        self.features=nn.Sequential(nn.Conv2d(7,24,3,padding=1),nn.SiLU(),nn.AvgPool2d(2),
                                    nn.Conv2d(24,24,3,padding=1),nn.SiLU(),nn.AvgPool2d(2),nn.Flatten(),
                                    nn.Linear(24*4*4,64),nn.SiLU(),nn.Linear(64,2))
        nn.init.zeros_(self.features[-1].weight);nn.init.zeros_(self.features[-1].bias)
        positions=torch.arange(19,dtype=torch.float32)-9
        y,x=torch.meshgrid(positions,positions,indexing='ij')
        self.register_buffer('grid',torch.stack((y,x)))

    def forward(self,raw):
        rgb=raw[:,:3].float();mask=raw[:,6:7].float()/255
        delta=(rgb-raw[:,3:6].float())/32
        image=torch.cat((rgb/127.5-1,delta.clamp(-4,4),mask),dim=1)
        anchor=(self.grid*mask).sum((2,3))/mask.sum((2,3)).clamp_min(1)
        return anchor+self.features(image)


def prepare(root):
    for src in (root,root.parent/'lift-centers-504'):
        assert json.loads((src/'final.json').read_text())['quality']
    assert all(json.loads((root.parent/'center-only-reference/final.json').read_text())['gates'].values())
    dest=root/'upload';dest.mkdir(exist_ok=True)
    for s in (0,1):
        banks=[np.load(root/f'crops-{c}-{s}.npz') for c in range(4)]
        x,y,k=(np.concatenate([b[n] for b in banks]) for n in ('x','y','key'))
        ids=np.unique(np.concatenate([np.load(root/f'{c}.npz')['targets'][:,0] for c in range(4)]))
        assert len(ids)==96 and (ids//1000000==505).all() and np.isin(k[:,0],ids).all()
        assert x.dtype==np.uint8 and x.shape[1:]==(7,19,19) and np.isfinite(y).all() and np.max(abs(y))<=8
        sizes=np.array([(k[:,0]==i).sum() for i in ids])
        table=np.zeros((96,sizes.max()),np.int32)
        for j,i in enumerate(ids):table[j,:sizes[j]]=np.flatnonzero(k[:,0]==i)
        np.savez_compressed(dest/f'{s}.npz',x=x,y=y,table=table,count=sizes)
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(dest.glob('*.npz'))}
    Path(__file__).with_name('precise-center-lock.json').write_text(json.dumps(hashes,indent=2)+'\n')


def augment(x,target,flips):
    for axis in (0,1):
        flag=flips[axis]
        x=torch.where(flag[:,None,None,None],x.flip((2+axis,)),x)
        target[:,axis]=torch.where(flag,-target[:,axis],target[:,axis])
    return x,target


def train(root,out):
    verify(root,'precise-center-lock.json');out.mkdir(exist_ok=True,parents=True)
    for s in (0,1):
        with np.load(root/f'{s}.npz') as z:
            x=torch.from_numpy(z['x']).cuda();y=torch.from_numpy(z['y']).cuda()
            count,table=z['count'],z['table']
        for j,arm in enumerate(('rounded','fractional')):
            if (out/f'{s}-{arm}-8000.pt').exists():continue
            torch.manual_seed(505290+s);rng=np.random.default_rng(505291+s)
            model=LocalCenter().cuda().to(memory_format=torch.channels_last)
            opt=torch.optim.AdamW(model.parameters(),lr=.0003)
            for step in range(1,8001):
                layouts=rng.integers(len(count),size=96)
                layouts=layouts[count[layouts]>0]  # A missed layout supplies no coordinate gradient.
                indices=table[layouts,rng.integers(count[layouts])]
                target=y[indices]
                if arm=='rounded':target=target.round()
                flips=torch.from_numpy(rng.random((2,len(indices)))<.5).cuda()
                inputs,target=augment(x[indices],target,flips)
                loss=nn.functional.smooth_l1_loss(model(inputs),target,beta=.5)
                opt.zero_grad(set_to_none=True);loss.backward();opt.step()
                if step%500==0:
                    assert torch.isfinite(loss)
                    print('center_precision_step',(2*s+j)*8000+step,s,arm,float(loss.detach()),flush=True)
                if step in (2000,8000):save(out/f'{s}-{arm}-{step}.pt',model.state_dict())


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('out',type=Path,nargs='?');a=p.parse_args()
    if a.out is None:prepare(a.root)
    else:train(a.root,a.out)
