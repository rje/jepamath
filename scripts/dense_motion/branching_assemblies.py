"""Hold local join dimensions fixed across a straight line, a bend and a branch."""
import argparse,json
from collections import Counter
from itertools import product
from pathlib import Path
import numpy as np
import torch
from dense_motion.four_cap_transfer import build_chain,observed_pairs,load,Reject

GRAPHS=('straight','bend','branch')


@torch.inference_mode()
def pack(root,c,expansion=False):
    nets=[load(root.parent/'near-pair-fit',s,'near') for s in (0,1)]
    banks=[{k:[] for k in ('ids','rows','pair','x','patch','y')} for _ in nets];bad=Counter()
    for rank in range(16):
        for attempt in range(1000):
            ident=(438000000 if expansion else 437000000)+c*200000+rank*1000+attempt
            try:
                if expansion:
                    movies={(q,1,g):build_chain(ident,c,rank,(.85,1.15)[q],1,4,expansion=name)
                            for q in (0,1) for g,name in enumerate(('reference','weak','matched'))}
                    for q in (0,1):
                        for g in (1,2):np.testing.assert_array_equal(movies[q,1,g]['movies'][:,0],movies[q,1,0]['movies'][:,0])
                else:
                    movies={(q,t,g):build_chain(ident,c,rank,(.85,1.15)[q],t,4,graph=name)
                            for q,t in product((0,1),repeat=2) for g,name in enumerate(GRAPHS)}
                break
            except Reject as e:bad[str(e)]+=1
        else:raise RuntimeError((c,rank,bad))
        for bank in banks:bank['ids'].append(ident)
        for (q,t,g),z in movies.items():
            np.testing.assert_allclose(z['area'],movies[q,t,0]['area'],rtol=1e-12,atol=0)
            if c==rank==0 and q==1:np.savez_compressed(root/f'example-{t}-{g}.npz',movies=z['movies'])
            for s,bank in enumerate(banks):
                for w,(n,pairs,x,rgb,y,known) in enumerate(observed_pairs(z,nets[s])):
                    bank['rows'].append([ident,q,t,g,w,n,len(pairs),known]);bank['pair'].extend(pairs)
                    bank['x'].extend(x);bank['patch'].extend(rgb);bank['y'].extend(y)
    for s,b in enumerate(banks):np.savez_compressed(root/'held'/f'{c}-{s}.npz',**b)
    (root/f'cell-{c}.json').write_text(json.dumps(dict(ids=banks[0]['ids'],rejected=bad))+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('c',type=int)
    p.add_argument('--expansion',action='store_true');a=p.parse_args();pack(a.root,a.c,a.expansion)
