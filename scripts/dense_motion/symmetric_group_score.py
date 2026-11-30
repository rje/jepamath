"""Compare native learned decisions with playback-logit averaging and previously calibrated rigidity."""
import argparse
import json
from pathlib import Path
from itertools import product
import numpy as np
import torch
from dense_motion.direction_practice_score import physical_queries, draws, describe, read, tensors, reader

@torch.inference_mode()
def score(root):
    home=root.parent;bank=home/'direction-balanced-held/bank';study=home/'direction-balanced-practice'
    locked=json.loads((home/'approaching-caps/distance-lock.json').read_text())
    ref=json.loads((study/'branch-final.json').read_text())['systems']
    stats,archive,coverage,gates={},{},{},{}
    rd=draws(4,16,469817)
    for seed in (0,1):
        b=read(bank,seed);x,base=tensors(b);matched=[];spans=[];off=0
        for c in range(4):
            with np.load(root/f'match-{c}-{seed}.npz') as m:
                a=m['matches'];a[:,:2]+=off;matched.append(a)
                spans.append(m['span']);off+=len(m['span'])
        assert off==len(base)
        f,r,known,correct=np.concatenate(matched).T
        assert len(set(f))==len(f) and len(set(r))==len(r) and not set(f)&set(r)
        coverage[seed]=dict(matched=len(f),total=len(base),known=int(known.sum()),correct=int(correct.sum()))
        spans=np.concatenate(spans)
        rig=spans<=locked[str(seed)]['threshold']
        prob=torch.from_numpy(4*b['features'][:,:,0]).sigmoid().numpy()
        avg=(prob*b['available']).sum(1)/b['available'].sum(1)
        methods={'motion':b['motion']<.5,'rigidity':rig,'rigid_first':rig&(prob[:,0]<.5),'rigid_mean':rig&(avg<.5)}
        for arm in ('start','forward','balanced'):
            path=(home/'temporal-connection'/'results'/f'{seed}-temporal-8000.pt' if arm=='start'
                  else study/'results'/f'{seed}-{arm}-8000.pt')
            net=reader().eval();net.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
            logit=(base+net(x).flatten()).numpy()
            methods[arm]=logit<0
            pooled=logit.copy();pooled[f]=pooled[r]=.5*(logit[f]+logit[r])
            methods[arm+'_pooled']=pooled<0
        for arm,j in methods.items():
            hits,_=physical_queries(b,j,settings=6)
            for d in (0,1):
                cells=[]
                for q,g in product((0,1),range(3)):
                    h=hits[:,q,3*d+g];v=h.all((1,2));key=f'{seed}_{arm}_{d}_{q}_{g}'
                    archive[key]=v;stats[key]=dict(complete=describe(v,rd),direct=describe(h.mean((1,2)),rd));cells.append(v)
                    if arm in ('start','forward','balanced'):
                        assert abs(v.mean()-ref[f'{seed}_{d}_{q}_{g}_{arm}']['complete'][0])<1e-9
                vec=np.mean(cells,axis=0);key=f'{seed}_{arm}_{d}';archive[key]=vec;stats[key]=describe(vec,rd)
                if arm.endswith('_pooled'):
                    stats[key+'_gain']=describe(vec-archive[f"{seed}_{arm.removesuffix('_pooled')}_{d}"],rd)
            gates[f'{seed}_{arm}']=all(stats[f'{seed}_{arm}_{d}'][0]>=.75 for d in (0,1))
    np.savez_compressed(root/'layouts.npz',**archive)
    (root/'final.json').write_text(json.dumps(dict(systems=stats,coverage=coverage,gates=gates,thresholds=locked),indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path)
    score(p.parse_args().root)
