"""Fit matched residual classifiers for first-frame or five-frame physical connection evidence."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import torch
from torch import nn
from dense_motion.appearance_lesson_fit import read,save,verify

ARMS=('static','temporal')
END=8000


def tensors(bank):
    motion=torch.as_tensor(bank['motion'],dtype=torch.float32).clamp(1.e-6,1-1.e-6).logit().clamp(-12,12)/4
    frames=torch.as_tensor(bank['features'],dtype=torch.float32)
    valid=torch.as_tensor(bank['available'],dtype=torch.float32)
    assert frames.shape==(len(motion),5,49) and valid.shape==(len(motion),5)
    assert torch.all(valid[:,0]==1)
    x=torch.cat((motion[:,None],valid,frames[:,0],(frames[:,1:]-frames[:,:1]).flatten(1)),1)
    base=4*torch.maximum(x[:,0],x[:,6])
    assert torch.isfinite(x).all()
    return x,base


def arm_input(x,arm):
    if arm=='temporal':return x
    if arm!='static':raise ValueError(arm)
    static=x.clone()
    static[:,55:]=0
    return static


def reader():
    net=nn.Sequential(nn.Linear(251,48),nn.SiLU(),nn.Linear(48,1))
    nn.init.zeros_(net[-1].weight);nn.init.zeros_(net[-1].bias)
    return net


def prepare(root):
    dest=root/'upload';dest.mkdir(exist_ok=True)
    out={}
    for s in (0,1):
        b=read(root/'train',s);ids=b['ids'];assert len(ids)==len(set(ids))==192 and (ids//1000000==463).all()
        keys=b['key'];assert len(np.unique(keys,axis=0))==len(keys)
        x,base=tensors(b);y=b['y'];assert set(y)=={0.,1.}
        pools=[np.flatnonzero((keys[:,0]==i)&(keys[:,1]==g)) for i in ids for g in range(3)]
        count=np.array([len(a) for a in pools]);assert (count>0).mean()>=.95
        table=np.zeros((len(pools),count.max()),np.int32)
        for i,a in enumerate(pools):table[i,:len(a)]=a
        totals=sum(np.array(json.loads((root/'train'/f'audit-{c}.json').read_text())['counts'])[s] for c in range(4))
        info=[]
        for g,(candidate,known,tracked,joined) in enumerate(totals.tolist()):
            sel=keys[:,1]==g;assert known==sel.sum() and known>=.90*candidate and min(joined,known-joined)>100
            avail=b['available'][sel];logits=b['features'][sel,:,0]*4
            avg=(torch.from_numpy(logits).sigmoid().numpy()*avail).sum(1)/avail.sum(1)
            answered=np.maximum(b['motion'][sel],avg)>=.5
            info.append(dict(candidates=candidate,known=known,joined=joined,separate=known-joined,all_five=tracked,
                             initial_errors=int(((base.numpy()[sel]>=0)!=y[sel]).sum()),average_errors=int((answered!=y[sel]).sum())))
        static=arm_input(x,'static')
        torch.testing.assert_close(x[:,:55],static[:,:55])
        assert (static[:,55:]==0).all() and (abs(x[:,55:]).amax(1)>0).float().mean()>.80
        out[s]=dict(layouts=len(ids),pools=len(pools),empty_layout_regimes=[[int(ids[i//3]),int(i%3)] for i in np.flatnonzero(count==0)],regimes=info)
        np.savez_compressed(dest/f'{s}.npz',x=x.numpy(),base=base.numpy(),y=y.astype(np.float32),pool=table,count=count)
    (root/'coverage.json').write_text(json.dumps(out,indent=2)+'\n')
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(dest.iterdir())}
    assert len(hashes)==2
    Path(__file__).with_name('temporal-connection-lock.json').write_text(json.dumps(hashes,indent=2)+'\n')


def fit(folder,out):
    verify(folder,'temporal-connection-lock.json');out.mkdir(exist_ok=True,parents=True)
    for s in (0,1):
        b=np.load(folder/f'{s}.npz');X=torch.from_numpy(b['x']).cuda()
        base,y=[torch.from_numpy(b[k]).cuda() for k in ('base','y')];pool,count=b['pool'],b['count']
        for j,arm in enumerate(ARMS):
            if (out/f'{s}-{arm}-{END}.pt').exists():continue
            torch.manual_seed(463734+s);net=reader().cuda()
            x=arm_input(X,arm);opt=torch.optim.AdamW(net.parameters(),lr=.0003);rng=np.random.default_rng(463913+s)
            for step in range(1,END+1):
                cells=rng.integers(len(count),size=96);ix=pool[cells,(rng.random(96)*count[cells]).astype(int)]
                score=base[ix]+net(x[ix]).flatten()
                loss=nn.functional.binary_cross_entropy_with_logits(score,y[ix],reduction='none')
                observed=torch.as_tensor(count[cells]>0,device=loss.device)
                err=(loss*observed).mean()
                opt.zero_grad(set_to_none=True);err.backward();opt.step()
                if step%500==0:
                    assert torch.isfinite(err)
                    print('temporal_step',(s*2+j)*END+step,s,arm,float(err.detach()),flush=True)
                if step in (2000,END):save(out/f'{s}-{arm}-{step}.pt',net.state_dict())


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('out',nargs='?',type=Path);a=p.parse_args()
    if a.out:fit(a.root,a.out)
    else:prepare(a.root)
