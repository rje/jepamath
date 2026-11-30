"""Independent branch and subtle-movement comparison for a motion-only structural change."""
import argparse,json
from collections import Counter
from itertools import product
from pathlib import Path
import numpy as np
import torch
from dense_motion.four_cap_transfer import build_chain,load,observed_pairs,Reject

SETTINGS=('branch-tabs','branch-touching','weak','matched')


@torch.inference_mode()
def pack(root,c,panel=443,home=None):
    home=root.parent if home is None else home
    nets=[load(home/'near-pair-fit',s,'near') for s in (0,1)]
    banks=[{k:[] for k in ('ids','rows','pair','x','patch','y')} for net in nets];bad=Counter()
    for rank in range(16):
        for at in range(1000):
            ident=panel*1000000+c*200000+rank*1000+at
            try:
                clips={(q,g):build_chain(ident,c,rank,(.85,1.15)[q],g!=0,4,graph='branch' if g<2 else None,
                                         expansion=SETTINGS[g] if g>=2 else None) for q,g in product((0,1),range(4))}
                for q in (0,1):np.testing.assert_array_equal(clips[q,2]['movies'][:,0],clips[q,3]['movies'][:,0])
                break
            except Reject as e:bad[str(e)]+=1
        else:raise RuntimeError((c,rank,bad))
        for b in banks:b['ids'].append(ident)
        for (q,g),z in clips.items():
            if rank==c==q==0:np.savez_compressed(root/f'example-{g}.npz',movies=z['movies'])
            for s,b in enumerate(banks):
                for w,(n,pairs,x,patch,y,known) in enumerate(observed_pairs(z,nets[s])):
                    b['rows'].append([ident,q,g,w,n,len(pairs),known]);b['pair'].extend(pairs)
                    b['x'].extend(x);b['patch'].extend(patch);b['y'].extend(y)
    for s,b in enumerate(banks):np.savez_compressed(root/'held'/f'{c}-{s}.npz',**b)
    (root/f'cell-{c}.json').write_text(json.dumps(dict(ids=banks[0]['ids'],rejected=bad))+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('c',type=int)
    args=p.parse_args();pack(args.root,args.c)
