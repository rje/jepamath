"""Matched graph and motion support for training, with branching withheld."""
import argparse,json
from collections import Counter
from itertools import product
from pathlib import Path
import numpy as np
import torch
from dense_motion.four_cap_transfer import build_chain,observed_pairs,load,Reject
from dense_motion.branching_assemblies import GRAPHS


@torch.inference_mode()
def pack(root,c,kind):
    detectors=[load(root.parent/'near-pair-fit',s,'near') for s in (0,1)]
    data=[{k:[] for k in ('ids','rows','pair','key','x','patch','y')} for _ in detectors];bad=Counter()
    for rank in range(48 if kind=='upload' else 16):
        rng=np.random.default_rng(439181+c*100+rank);scale=rng.uniform(.75,1.25);weak=rng.uniform(.30,.75)
        for attempt in range(1000):
            if kind=='upload':ident=439000000+c*200000+rank*1000+attempt
            else:ident=440000000+(400000 if kind=='expansion' else 0)+c*80000+rank*1000+attempt
            try:
                if kind=='upload':
                    movies={(0,0,2*b+w):build_chain(ident,c,rank,scale,False,4,nudge=True,graph=GRAPHS[b],nudge_scale=(weak if w else 1.))
                            for b,w in product((0,1),repeat=2)}
                elif kind=='graphs':
                    movies={(q,t,g):build_chain(ident,c,rank,(.85,1.15)[q],t,4,graph=name)
                            for q,t in product((0,1),repeat=2) for g,name in enumerate(GRAPHS)}
                else:
                    movies={(q,1,g):build_chain(ident,c,rank,(.85,1.15)[q],1,4,expansion=name)
                            for q in (0,1) for g,name in enumerate(('reference','weak','matched'))}
                break
            except Reject as e:bad[str(e)]+=1
        else:raise RuntimeError((kind,c,rank,bad))
        for bank in data:bank['ids'].append(ident)
        for (q,t,g),z in movies.items():
            np.testing.assert_allclose(z['area'],movies[q,t,0]['area'],rtol=1e-12,atol=0)
            if kind=='expansion':np.testing.assert_array_equal(z['movies'][:,0],movies[q,t,0]['movies'][:,0])
            if kind=='upload' and g%2:np.testing.assert_array_equal(z['movies'][:,0],movies[q,t,g-1]['movies'][:,0])
            if rank==c==q==0 and (kind=='upload' or t==1):
                np.savez_compressed(root/f'{kind}-example-{g}.npz',movies=z['movies'])
            for s,bank in enumerate(data):
                for w,(n,pairs,x,rgb,y,known) in enumerate(observed_pairs(z,detectors[s])):
                    bank['rows'].append([ident,q,t,g,w,n,len(pairs),known]);bank['pair'].extend(pairs)
                    bank['key'].extend([[ident,g,q,t,0,w,a,b] for a,b in pairs])
                    bank['x'].extend(x);bank['patch'].extend(rgb);bank['y'].extend(y)
    for s,b in enumerate(data):np.savez_compressed(root/kind/f'{c}-{s}.npz',**b)
    (root/f'{kind}-{c}.json').write_text(json.dumps(dict(ids=data[0]['ids'],rejected=bad))+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('c',type=int);p.add_argument('kind',choices=('upload','graphs','expansion'))
    a=p.parse_args();pack(a.root,a.c,a.kind)
