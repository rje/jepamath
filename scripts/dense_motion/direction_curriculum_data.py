"""Cache matched crowded motions and native-region departure targets for the curriculum."""
import argparse,json
from collections import Counter
from itertools import product
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
import torch
from dense_motion.third_group_data import build,load,Reject,partition,window
from dense_motion.crowded_binding_data import candidates

@torch.inference_mode()
def run(root,c):
    nets=[load(root.parent/'near-pair-fit',s,'near') for s in (0,1)]
    records=[dict(x=[],y=[],key=[]) for net in nets];ids=[];bad=Counter();stats={}
    for rank in range(24):
        for at in range(1800):
            ident=413000000+c*200000+rank*1000+(at//1000)*65000+at%1000
            try:variants=[build(ident,c,rank,direction=sign,departures=True) for sign in (1,-1)];break
            except Reject as e:bad[str(e)]+=1
        else:raise RuntimeError((rank,c,bad))
        ids.append(ident)
        for n in (2,3):
            check=lambda z:z[f'movies{n}'][:,0]
            assert np.array_equal(check(variants[0]),check(variants[1]))
            assert np.array_equal(variants[0][f'departures{n}'],variants[1][f'departures{n}'])
        for direction,z in enumerate(variants):
            for n in (2,3):
                images=z[f'movies{n}']
                raw=images.reshape(-1,128,128,3);change=abs(raw.astype(np.int16)-z['empty']).max(-1)>10
                for seed,net in enumerate(nets):
                    masks=[]
                    for pred,t in zip(net(torch.from_numpy(raw)).numpy(),change,strict=True):
                        m=partition(pred,window(z))[0]
                        masks.append(m[(m&t).sum((1,2))>=.5*m.sum((1,2))])
                    for w,world in enumerate(product((0,1),repeat=n)):
                        ms=masks[5*w:5*w+5];pts=[np.array([np.argwhere(v).mean(0) for v in m]).reshape(-1,2) for m in ms]
                        loc=np.full((5,max(map(len,pts)),2),np.nan)
                        for j,p in enumerate(pts):loc[j,:len(p)]=p
                        _,pairs,X=candidates(loc)
                        delta=abs(images[w,0].astype(np.int16)-z[f'departures{n}'][w]).max(-1)>10
                        gone=(ms[0][:,None]&delta).sum((-1,-2))>=.5*ms[0].sum((-1,-2))[:,None]
                        dist=cdist(pts[0],z[f'physical{n}'][w])
                        ai,bi=linear_sum_assignment(dist)
                        owner={a:b for a,b in zip(ai,bi,strict=True) if dist[a,b]<=4}
                        for (a,b),x in zip(pairs,X,strict=True):
                            y=float(gone[a].argmax()!=gone[b].argmax()) if gone[a].sum()==gone[b].sum()==1 else np.nan
                            tally=stats.setdefault(f'{seed}_{direction}_{n}',Counter())
                            tally['all']+=1
                            if np.isfinite(y):
                                tally['labeled']+=1
                                if a in owner and b in owner:
                                    i,j=owner[a],owner[b]
                                    tally['mapped']+=1
                                    tally['correct']+=int(y==float(i//2!=j//2 or world[i//2]))
                            rec=records[seed]
                            rec['x'].append(x);rec['y'].append(y);rec['key'].append((ident,direction,n,w,a,b))
        print(c,rank,ident,flush=True)
    for s,rec in enumerate(records):np.savez_compressed(root/'upload'/f'{c}-{s}.npz',ids=ids,**rec)
    (root/f'teacher-{c}.json').write_text(json.dumps(dict(rejections=bad,cells=stats),indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('camera',type=int)
    a=p.parse_args();run(a.root,a.camera)
