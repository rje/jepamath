"""Cache observed RGB-derived cap trajectories and future visual readouts without numeric supervision."""
import argparse,json
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from dense_motion.striped_rigid import build,Reject,window,load,partition,hidden,FrozenModels


def track(positions):
    prev=None;first_center=None
    result=[]
    for centers in positions:
        ok=len(centers)==2
        if ok:
            a=np.asarray(centers)
            if prev is None:
                a=a[np.lexsort((a[:,1],a[:,0]))]
                first_center=a.mean(0)
            elif np.linalg.norm(a[::-1]-prev,axis=1).sum()<np.linalg.norm(a-prev,axis=1).sum():
                a=a[::-1]
            prev=a
        points=np.zeros(4) if prev is None else ((prev-first_center)/32).ravel()
        result.append(np.r_[points,float(ok)])
    return np.array(result)


@torch.inference_mode()
def cache(root,c,split):
    nets=[load(root.parent/'near-pair-fit',s,'near') for s in (0,1)]
    head=FrozenModels(root.parent);ws=np.load(root.parent/'stock-invariance/results/directions.npz')
    out={};bad=Counter()
    for rank in range(48 if split=='upload' else 16):
        for at in range(3000):
            sid=({'upload':398,'held':399,'rotation':400,'stationary':400}[split])*1000000+c*200000+(at//1000)*60000+rank*1000+(at%1000)
            try:
                if split in ('rotation','stationary'):
                    variants=[build(sid,c,rank,intervention=True,removal=True,challenge=tag) for tag in ('rotation','stationary')]
                    z=variants[int(split=='stationary')]
                else:z=build(sid,c,rank,intervention=True,removal=True)
                break
            except Reject as e:bad[str(e)]+=1
        else:raise RuntimeError((c,rank,bad))
        out.setdefault('ids',[]).append(sid)
        if rank==0:np.savez_compressed(root/f'{split}-example-{c}.npz',**z)
        views=z['intervention'];ims=views.reshape(10,128,128,3)
        change=abs(ims.astype(np.int16)-z['closed']).max(-1)>10
        for s,net in enumerate(nets):
            pos=[]
            for p,ch in zip(net(torch.from_numpy(ims)).numpy(),change,strict=True):
                r=partition(p,window(z))[0]
                r=r[(r&ch).sum((1,2))>=.5*r.sum((1,2))]
                pos.append([np.mean(np.argwhere(m),axis=0) for m in r])
            normal=[]; common=[]
            for k in range(2):
                row=pos[5*k:5*k+5]
                normal.append(track(row+row[-2::-1]))
                # First three frames are lockstep in both histories.
                common.append(track([row[j] for j in [0,1,2,2,2,2,2,1,0]]))
            fut=hidden(z['future_after_one'],z,s,head,net)
            target=np.stack([h.sum(0) for h in fut])@ws[f'resize{s}']
            out.setdefault(f'x{s}',[]).append(normal)
            out.setdefault(f'common{s}',[]).append(common)
            out.setdefault(f'target{s}',[]).append(target)
    d=root/split;d.mkdir(exist_ok=True)
    np.savez_compressed(d/f'{c}.npz',**out)
    (root/f'{split}-{c}.json').write_text(json.dumps(dict(rejected=dict(bad)))+'\n')


def check(root):
    files=sorted((root/'upload').glob('*.npz'))
    assert len(files)==4
    q={}
    for s in range(2):
        y=np.concatenate([np.load(p)[f'target{s}'] for p in files])
        assert y.shape==(192,2)
        q[s]=dict(correct=float((abs(y-[0,1])<.5).all(1).mean()),means=y.mean(0).tolist())
    (root/'teacher.json').write_text(json.dumps(q,indent=2)+'\n')
    assert all(v['correct']>=.95 for v in q.values())
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path);p.add_argument('--cell',type=int);p.add_argument('--split',choices=['upload','held','rotation','stationary'])
    a=p.parse_args()
    if a.cell is None:check(a.root)
    else:cache(a.root,a.cell,a.split)
