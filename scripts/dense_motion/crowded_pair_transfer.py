"""Compare one fixed assembly reader and the historic crowd readout on identical native movies."""
import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path

import numpy as np
import torch

from dense_motion.third_group_data import build, load, Reject
from dense_motion.four_cap_transfer import observed_pairs
from dense_motion.chain_length_score import BindingModel, batch_scores, components, describe, draws, model, patch_scores, read
from dense_motion.two_groups_score import greedy
from dense_motion.turn_nudge_fit import ARMS


@torch.inference_mode()
def pack(root, cell, *, panel=444, home=None):
    home = root.parent if home is None else home
    detectors = [load(home / 'near-pair-fit', s, 'near') for s in (0, 1)]
    banks = [{k: [] for k in ('ids','rows','pair','x','patch','y')} for _ in detectors]
    rejected = Counter()
    for rank in range(16):
        signs = np.array([1, -1, (-1)**(rank//2)]) * (-1)**(rank+cell)
        for attempt in range(1800):
            ident = panel*1000000 + cell*200000 + rank*1000 + (attempt//1000)*65000 + attempt%1000
            try:
                variants = [build(ident,cell,rank,direction=sign,balanced=True,departures=True) for sign in (1,-1,signs)]
                break
            except Reject as ex:
                rejected[str(ex)] += 1
        else:
            raise RuntimeError((cell,rank,rejected))
        for b in banks:
            b['ids'].append(ident)
        for mode, z in enumerate(variants):
            for n in (2,3):
                movies = z[f'movies{n}']
                np.testing.assert_array_equal(movies[:,0],variants[0][f'movies{n}'][:,0])
                np.testing.assert_array_equal(z[f'departures{n}'], variants[0][f'departures{n}'])
                native = dict(z, movies=movies, departures=z[f'departures{n}'])
                if rank==cell==0:
                    np.savez_compressed(root/f'example-{mode}-{n}.npz', movies=movies, empty=z['empty'])
                for detector, b in zip(detectors,banks,strict=True):
                    for w,(num,pairs,x,patch,y,known) in enumerate(observed_pairs(native,detector)):
                        b['rows'].append([ident,mode,n,w,num,len(pairs),known]);b['pair'].extend(pairs)
                        b['x'].extend(x);b['patch'].extend(patch);b['y'].extend(y)
        print(cell,rank,ident,sum(rejected.values()),flush=True)
    for s,b in enumerate(banks):
        np.savez_compressed(root/'held'/f'{cell}-{s}.npz',**b)
    (root/f'cell-{cell}.json').write_text(json.dumps(dict(rejections=rejected,ids=banks[0]['ids']))+'\n')


def predict(bank, motion, appearance):
    ids=bank['ids'];assert len(set(ids))==64 and np.all(ids//1000000==444)
    lookup={v:i for i,v in enumerate(ids)}
    dist=32*np.linalg.norm(bank['x'][:,0,0,:2]-bank['x'][:,0,1,:2],axis=1)
    methods=('old','components12','components16','full','departure')
    data={(mode,n,arm):np.full((64,2**n),-1) for mode,n,arm in product(range(3),(2,3),methods)}
    off=0
    for ident,mode,n,w,num,k,known in bank['rows']:
        sl=slice(off,off+k);off+=k
        pairs=bank['pair'][sl];p=motion[sl];near=dist[sl]<=12
        # At the initial pose centers are measured in native pixels. Subtracting
        # the pair midpoint on input does not affect the candidate distance.
        keep=p<.5
        legacy=num-len(greedy([(v,a,b) for v,(a,b) in zip(p[keep&near],pairs[keep&near],strict=True)]))
        values=[legacy,*[components(num,pairs[mask])[0] for mask in (keep&near,keep,keep&(appearance[sl]<.5),bank['y'][sl]==0)]]
        for arm,value in zip(methods,values,strict=True):
            a=data[mode,n,arm];ix=lookup[ident],w
            assert a[ix]==-1
            a[ix]=value
    assert off==len(motion) and all((v>=0).all() for v in data.values())
    return data


def score(root):
    summary={};gates={};records={};effects={}
    rd=draws(4,16,444617)
    for s in (0,1):
        b=read(root/'held',s);records['ids']=b['ids']
        for arm in ('start',*ARMS):
            turn=root.parent/'turn-nudge'
            f=turn/'start'/f'{s}-mixed.pt' if arm=='start' else turn/'results'/f'{s}-{arm}.pt'
            w=torch.load(f,map_location='cpu',weights_only=True)
            m=BindingModel('raw').eval();m.load_state_dict(w['motion'])
            a=model().eval();a.load_state_dict(w['appearance'])
            data=predict(b,batch_scores(m,b['x']),patch_scores(a,b['patch'],'full'))
            for (mode,n,reader),p in data.items():
                if reader=='departure' and arm!='start':continue
                key=f'{s}_{mode}_{n}_{reader}_{arm}';records[key]=p
                words=np.array(list(product((0,1),repeat=n)));truth=n+words.sum(1)
                hit=p==truth
                unit=[describe(p[:,w+(1<<(n-1-j))]-p[:,w]==1,rd) for w,word in enumerate(words) for j in np.flatnonzero(word==0)]
                v=summary[key]=dict(joint=describe(hit.all(1),rd), direct=describe(hit.mean(1),rd), units=unit)
                gates[key]=bool(v['joint'][0]>=.75 and v['direct'][0]>=.85 and min(x[0] for x in unit)>=.75)
        truth=3+np.array(list(product((0,1),repeat=3))).sum(1)
        def ok(mode,arm):
            return (records[f'{s}_{mode}_3_full_{arm}']==truth).all(1).astype(float)
        val=effects[str(s)]=describe(np.mean([ok(mode,'both')-ok(mode,'baseline') for mode in (0,2)],axis=0),rd)
        gates[f'{s}_replicated_loss']=bool(val[0]<-.05 and val[2]<0)
    np.savez_compressed(root/'final-layouts.npz',**records)
    (root/'final.json').write_text(json.dumps(dict(systems=summary,gates=gates,effects=effects),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--cell',type=int)
    args=p.parse_args()
    if args.cell is None:score(args.root)
    else:pack(args.root,args.cell)
