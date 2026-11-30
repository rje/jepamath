"""Matched rotation experience versus a distance-preserving change of coordinate frame."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import torch
from dense_motion.one_removal_fit import model,reverse
ARMS=('raw_plain','raw_mixed','bearing_plain','bearing_mixed')


def orient(x):
    """Hold the observed initial bearing fixed while preserving the projected center and length."""
    shape=x.shape
    a=x.reshape(-1,9,5)
    pts=a[:,:,:4].reshape(-1,9,2,2)
    d=pts[:,:,1]-pts[:,:,0];length=np.linalg.norm(d,axis=-1)
    available=(a[:,:,4]>0)&(length>0)
    start=available.argmax(1)
    unit=d[np.arange(len(a)),start]/np.maximum(length[np.arange(len(a)),start,None],1e-9)
    center=pts.mean(2)
    offset=unit[:,None,:]*length[:,:,None]*.5
    out=a.copy()
    out[:,:,:4]=np.stack([center-offset,center+offset],axis=2).reshape(-1,9,4)
    return out.reshape(shape)


def read_bank(root):
    archive={}
    for c in range(4):
        with np.load(root/f'{c}.npz') as z:
            for k,v in z.items():archive.setdefault(k,[]).append(v)
    return {k:np.concatenate(v) for k,v in archive.items()}


def run(root,out):
    out.mkdir(parents=True,exist_ok=True)
    book=json.loads(Path(__file__).with_name('rotation-lock.json').read_text())
    assert all(hashlib.sha256((root/k).read_bytes()).hexdigest()==v for k,v in book.items())
    data=read_bank(root);ids=data['ids']
    assert len(set(ids))==len(ids)>=.9*192 and np.all(ids//1000000==398)
    for s in (0,1):
        target=torch.tensor(data[f'target{s}'].reshape(-1),device='cuda',dtype=torch.float32)
        for ai,arm in enumerate(ARMS):
            plain,mixed=[data[f'{s}_{k}'].reshape(-1,9,5) for k in ('ordinary','rotation')]
            if arm.startswith('bearing'):plain,mixed=orient(plain),orient(mixed)
            a,b=[torch.from_numpy(v.astype(np.float32)).cuda() for v in (plain,mixed)]
            torch.manual_seed(398171+s);rng=np.random.default_rng(398135+s)
            treatment=np.random.default_rng(402115+s)
            net=model().cuda();opt=torch.optim.AdamW(net.parameters(),lr=.002)
            for step in range(1,2001):
                ix=rng.integers(len(a),size=128);swap=torch.from_numpy(rng.random(128)<.5).cuda()
                draw=torch.from_numpy(treatment.random(128)<.5).cuda()
                v=torch.where(draw[:,None,None],b[ix],a[ix]) if arm.endswith('_mixed') else a[ix]
                pred=net(torch.where(swap[:,None,None],reverse(v),v)).flatten()
                loss=torch.nn.functional.smooth_l1_loss(pred,target[ix],beta=.5)
                opt.zero_grad(set_to_none=True);loss.backward();opt.step()
                if step%250==0:print('rotation_step',8000*s+2000*ai+step,s,arm,float(loss.detach()),flush=True)
            assert torch.isfinite(loss)
            torch.save(net.cpu().state_dict(),out/f'{s}-{arm}.pt')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();run(a.root,a.out)
