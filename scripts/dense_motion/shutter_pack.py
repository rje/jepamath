"""Render fractional physical openings and cache only quantities and changes observable from video."""
import argparse,json
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from dense_motion.three_covers import build,Reject,window,load,partition,hidden,FrozenModels

@torch.inference_mode()
def run(root,c,base=403):
    home=next(d for d in root.resolve().parents if (d/"near-pair-fit").is_dir())
    nets=[load(home/'near-pair-fit',s,'near') for s in (0,1)]
    heads=FrozenModels(home);w=np.load(home/'stock-invariance/results/directions.npz')
    data={};bad=Counter()
    for rank in range(16):
        for at in range(500):
            sid=base*1000000+c*200000+rank*1000+at
            try:z=build(sid,c,rank,places=4,shutters=True);break
            except Reject as e:bad[str(e)]+=1
        else:raise RuntimeError((c,rank,bad))
        if rank==0:np.savez_compressed(root/f'example-{c}.npz',**z)
        # The table is just a cache of deterministic per-RGB measurements. Entry zero is the observed closed picture.
        ims=np.concatenate((z['closed'][None],z['stages'].reshape(-1,128,128,3)))
        assert np.array_equal(ims[4::4],z['glimpses'])
        changed=abs(ims.astype(np.int16)-ims[0]).max(-1)>10
        area=changed.sum((1,2))
        xy=np.stack([np.argwhere(m).mean(0) if m.any() else [0.,0.] for m in changed])
        for k,v in [('ids',sid),('area',area),('xy',xy),('delta',z['cull_rgb_diff'])]:data.setdefault(k,[]).append(v)
        for s,net in enumerate(nets):
            raw=[partition(p,window(z))[0] for p in net(torch.from_numpy(ims)).numpy()]
            rr=[m[(m&ch).sum((1,2))>=.5*m.sum((1,2))] for m,ch in zip(raw,changed,strict=True)]
            h=hidden(ims,z,s,heads,regions=rr)
            data.setdefault(f'v{s}',[]).append(np.stack([u.sum(0) for u in h])@w[f'resize{s}'])
    np.savez_compressed(root/f'cell-{c}.npz',**data)
    (root/f'manifest-{c}.json').write_text(json.dumps(dict(rejected=dict(bad)))+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('c',type=int)
    a=p.parse_args();run(a.root,a.c)
