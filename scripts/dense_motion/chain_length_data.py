"""Collect matched short and long chains and extract observed departure targets."""
import argparse,json
from collections import Counter
from itertools import product
from pathlib import Path
import numpy as np
import torch
from dense_motion.four_cap_transfer import build_chain,observed_pairs,load,Reject


@torch.inference_mode()
def pack(root,c,train):
    nets=[load(root.parent/'near-pair-fit',s,'near') for s in (0,1)]
    banks=[{k:[] for k in ('ids','rows','key','pair','x','patch','y')} for _ in nets]
    mode='upload' if train else 'held';bad=Counter()
    for rank in range(48 if train else 16):
        size=np.random.default_rng(435193+c*100+rank).uniform(.75,1.25)
        for at in range(1000):
            ident=(435 if train else 436)*1000000+c*200000+rank*1000+at
            try:
                if train:
                    draws={(0,0,n):build_chain(ident,c,rank,size,False,n,nudge=True) for n in (3,4)}
                else:
                    draws={(q,t,n):build_chain(ident,c,rank,(.85,1.15)[q],t,n) for q,t,n in product((0,1),(0,1),(3,4))}
                break
            except Reject as e:bad[str(e)]+=1
        else:raise RuntimeError((c,rank,bad))
        for bank in banks:bank['ids'].append(ident)
        for (q,t,n),z in draws.items():
            if c==rank==q==0 and n==4:np.savez_compressed(root/f'{mode}-example-{t}.npz',movies=z['movies'])
            for s,bank in enumerate(banks):
                for w,(count,pairs,x,rgb,y,known) in enumerate(observed_pairs(z,nets[s])):
                    common=w if n==3 else w%4 if rank%2 else w//2
                    bank['rows'].append([ident,q,t,n,w,count,len(pairs),known])
                    bank['x'].extend(x);bank['patch'].extend(rgb);bank['y'].extend(y);bank['pair'].extend(pairs)
                    bank['key'].extend([[ident,n-3,q,t,0,common,a,b] for a,b in pairs])
    for s,b in enumerate(banks):np.savez_compressed(root/mode/f'{c}-{s}.npz',**b)
    (root/f'{mode}-{c}.json').write_text(json.dumps(dict(rejected=bad,ids=banks[0]['ids']))+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('c',type=int);p.add_argument('--train',action='store_true')
    a=p.parse_args();pack(a.root,a.c,a.train)
