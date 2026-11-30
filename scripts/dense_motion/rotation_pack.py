"""Pair video-derived cap trajectories across motion interventions with unchanged future outcomes."""
from pathlib import Path
import argparse,json
from collections import Counter
import numpy as np
import torch
from dense_motion.striped_rigid import build,load,partition,window,Reject,hidden,FrozenModels
from dense_motion.one_removal_pack import track

MODES=('ordinary','rotation','stationary','large_rotation')


@torch.inference_mode()
def pack(root,c,fit):
    home=root.parent;old=home/'one-removal'
    nets=[load(home/'near-pair-fit',s,'near') for s in (0,1)]
    heads=FrozenModels(home);ws=np.load(home/'stock-invariance/results/directions.npz')
    modes=MODES[:2] if fit else MODES
    base=np.load(old/'upload'/f'{c}.npz') if fit else None
    out={};bad=Counter()
    for rank in range(48 if fit else 16):
        paired={}
        for at in range(1 if fit else 3000):
            sid=int(base['ids'][rank]) if fit else 402000000+200000*c+(at//1000)*60000+rank*1000+at%1000
            try:
                for mode in modes:
                    paired[mode]=build(sid,c,rank,intervention=True,removal=True,challenge=None if mode=='ordinary' else mode)
                break
            except Reject as e:
                bad[str(e)]+=1;paired={}
        if not paired:
            if fit:continue
            raise RuntimeError((c,rank,bad))
        out.setdefault('ids',[]).append(sid)
        baseline=paired['ordinary']
        if not fit and rank==0:np.savez_compressed(root/f'example-{c}.npz',**paired['large_rotation'])
        for mode,z in paired.items():
            assert np.array_equal(baseline['future_after_one'],z['future_after_one'])
            ims=z['intervention'].reshape(10,128,128,3)
            change=abs(ims.astype(np.int16)-z['closed']).max(-1)>10
            for s,net in enumerate(nets):
                loc=[]
                for logits,ch in zip(net(torch.from_numpy(ims)).numpy(),change,strict=True):
                    rr=partition(logits,window(z))[0];rr=rr[(rr&ch).sum((1,2))>=.5*rr.sum((1,2))]
                    loc.append([np.argwhere(m).mean(0) for m in rr])
                x=np.stack([track(loc[j:j+5]+loc[j:j+4][::-1]) for j in (0,5)])
                out.setdefault(f'{s}_{mode}',[]).append(x)
                if mode=='ordinary':
                    h=hidden(z['future_after_one'],z,s,heads,net)
                    y=np.stack([u.sum(0) for u in h])@ws[f'resize{s}']
                    out.setdefault(f'target{s}',[]).append(y)
                    if fit:
                        np.testing.assert_allclose(x,base[f'x{s}'][rank],atol=1e-8)
                        np.testing.assert_allclose(y,base[f'target{s}'][rank],atol=1e-8)
    dst=root/('upload' if fit else 'held');dst.mkdir(exist_ok=True)
    np.savez_compressed(dst/f'{c}.npz',**out)
    (root/f'{dst.name}-{c}.json').write_text(json.dumps(dict(accepted=len(out['ids']),rejected=dict(bad)))+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('cell',type=int);p.add_argument('--fit',action='store_true')
    a=p.parse_args();pack(a.root,a.cell,a.fit)
