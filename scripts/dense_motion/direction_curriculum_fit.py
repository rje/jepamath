"""Cross direction variation with set-size variation using matched draws and fixed replay."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from dense_motion.crowded_binding_fit import read,model,permutation

ARMS=('out_two','both_two','out_mixed','both_mixed')


def draw_table(fresh):
    groups={}
    for i,(row,y) in enumerate(zip(fresh['key'],fresh['y'],strict=True)):
        if np.isfinite(y):
            ident,d,n,*_=row
            groups.setdefault((ident,d,n,int(y)),[]).append(i)
    shape=(len(fresh['ids']),2,2,2)
    counts=np.zeros(shape,dtype=int)
    table=np.zeros((*shape,max(map(len,groups.values()))),dtype=int)
    for (i,d,g,y) in np.ndindex(shape):
        rows=groups.get((fresh['ids'][i],d,2+g,y),[])
        counts[i,d,g,y]=len(rows)
        table[i,d,g,y,:len(rows)]=rows
    assert np.all(counts.sum(axis=0)>0)
    return table,counts


def verify(path,name):
    lock=json.loads(Path(__file__).with_name(name).read_text())
    assert all(hashlib.sha256((path/k).read_bytes()).hexdigest()==v for k,v in lock.items())


def train(fresh_root,replay_root,out):
    verify(fresh_root,'direction-curriculum-lock.json')
    verify(replay_root,'crowded-binding-lock.json')
    out.mkdir(exist_ok=True,parents=True)
    for s in (0,1):
        fresh=read(fresh_root,s);old=read(replay_root,s)
        assert len(set(fresh['ids']))==len(fresh['ids'])==96 and np.all(fresh['ids']//1000000==413)
        assert len(set(old['ids']))==len(old['ids'])==96 and np.all(old['ids']//1000000==409)
        table,counts=draw_table(fresh)
        valid=np.isfinite(old['y'])
        xx=[torch.from_numpy(a).cuda() for a in (old['x'][valid],fresh['x'])]
        yy=[torch.from_numpy(a.astype(np.float32)).cuda() for a in (old['y'][valid],fresh['y'])]
        for j,arm in enumerate(ARMS):
            torch.manual_seed(409732+s)
            rng=np.random.default_rng(413226+s)
            net=model().cuda();opt=torch.optim.AdamW(net.parameters(),lr=.0015)
            for step in range(1,2001):
                replay=rng.integers(len(xx[0]),size=64)
                layout=rng.integers(len(fresh['ids']),size=64)
                d,g,y=rng.integers(2,size=(3,64))
                if arm.startswith('out_'):d.fill(0)
                if arm.endswith('_two'):g.fill(0)
                # A detector can produce no candidate pair for a particular view.
                # Replace that draw with an eligible layout in the same treatment and visual class.
                missing=counts[layout,d,g,y]==0
                fallback=rng.random(64)
                for i in np.flatnonzero(missing):
                    eligible=np.flatnonzero(counts[:,d[i],g[i],y[i]])
                    layout[i]=eligible[int(fallback[i]*len(eligible))]
                key=(layout,d,g,y)
                at=(rng.random(64)*counts[key]).astype(int)
                ix=table[(*key,at)]
                x=torch.cat((xx[0][replay],xx[1][ix]))
                target=torch.cat((yy[0][replay],yy[1][ix]))
                a,b=torch.from_numpy(rng.random((2,len(x)))<.5).cuda()
                loss=nn.functional.binary_cross_entropy_with_logits(net(permutation(x,a,b)).flatten(),target)
                opt.zero_grad(set_to_none=True);loss.backward();opt.step()
                if step%250==0:print('direction_step',s*8000+j*2000+step,s,arm,float(loss.detach()),flush=True)
            assert torch.isfinite(loss)
            torch.save(net.cpu().state_dict(),out/f'{s}-{arm}.pt')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('fresh',type=Path);p.add_argument('replay',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();train(a.fresh,a.replay,a.out)
