"""Native contact and boundary footage at matched camera poses for training and evaluation."""
import argparse
from collections import Counter
from pathlib import Path
import json
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from dense_motion.three_cap_assembly import build,record,load,Reject
from dense_motion.crowded_binding_data import candidates
from dense_motion.appearance_lesson_data import patches
from dense_motion.connector_viewpoint import SETTINGS

VIEWS=('reference','tilt','intermediate','steep')


@torch.inference_mode()
def pack(root,c,train):
    nets=[load(root.parent/'near-pair-fit',s,'near') for s in (0,1)]
    banks=[{k:[] for k in ('x','patch','key','y','rows','anchor','ids')} for _ in nets]
    bad=Counter();audit=np.zeros((2,4),int);poses=[]
    for rank in range(48 if train else 16):
        scale=np.random.default_rng(429032+100*c+rank).uniform(.75,1.25)
        for at in range(2000):
            ident=(429 if train else 430)*1000000+c*200000+rank*1000+at//1000*70000+at%1000
            try:
                movies=({(i,0,0,0):build(ident,c,rank,scale=scale,matched=True,view=v)
                        for i,v in enumerate(VIEWS[:2])} if train else
                        {(i,q,t,m):build(ident,c,rank,scale=f,matched=True,touching=bool(t),outward=True,
                                        common_motion=bool(m),view=v) for i,v in enumerate(VIEWS)
                         for q,f in enumerate((.85,1.15)) for t,m in SETTINGS})
                break
            except Reject as e:bad[str(e)]+=1
        else:raise RuntimeError((c,rank,bad))
        for bank in banks:bank['ids'].append(ident)
        poses.append([np.stack([z['camera_pos'],z['camera_target']]) for (i,q,t,m),z in movies.items() if q==0 and t==0])
        for (i,q,t,m),z in movies.items():
            np.testing.assert_array_equal(z['material'],movies[0,q,t,m]['material'])
            if t:np.testing.assert_array_equal(z['movies'][:,0],np.broadcast_to(z['movies'][0,0],z['movies'][:,0].shape))
            if not train and rank==0 and q==1 and t==1:np.savez_compressed(root/'held'/f'example-{c}-{i}.npz',movies=z['movies'],empty=z['empty'])
            buf={};record(buf,z,rank,nets)
            for s,bank in enumerate(banks):
                paths=buf[f'{s}_{rank}'];events=buf[f'gone_{s}_{rank}']
                for w,clip in enumerate(paths):
                    n,pairs,x=candidates(clip,16)
                    dist=cdist(clip[0,:n],z['physical'][w]);a,b=linear_sum_assignment(dist);mapped=dist[a,b]<=4
                    anchor=np.full(n,-1,int);anchor[a[mapped]]=b[mapped]
                    owners=[0,w//2,w//2+w%2];flags=events[w]
                    bank['rows'].append([ident,i,q,t,m,w,n,len(pairs)])
                    bank['anchor'].extend(anchor);bank['x'].extend(x)
                    bank['patch'].extend(patches(clip[0],pairs,z['movies'][w,0],z['empty']))
                    for a,b in pairs:
                        known=flags[a].sum()==flags[b].sum()==1
                        y=float(flags[a].argmax()!=flags[b].argmax()) if known else np.nan
                        bank['key'].append([ident,i,q,t,m,w,a,b]);bank['y'].append(y)
                        audit[s,0]+=1;audit[s,1]+=int(known)
                        if known and min(anchor[a],anchor[b])>=0:
                            audit[s,2]+=1;audit[s,3]+=int(y==(owners[anchor[a]]!=owners[anchor[b]]))
    for s,b in enumerate(banks):
        # Mapping the native region to an annotated cap is only needed by held-out diagnostics.
        if train:b.pop('anchor')
        np.savez_compressed(root/('upload' if train else 'held')/f'{c}-{s}.npz',**b)
    tag='train' if train else 'held'
    np.savez_compressed(root/f'{tag}-poses-{c}.npz',poses=poses,ids=banks[0]['ids'])
    (root/f'{tag}-{c}.json').write_text(json.dumps(dict(rejected=bad,audit=audit.tolist()))+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('c',type=int);p.add_argument('--train',action='store_true')
    a=p.parse_args();pack(a.root,a.c,a.train)
