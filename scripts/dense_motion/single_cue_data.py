"""Matched footage with redundant or isolated sources of evidence for physical grouping."""
import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path

import numpy as np
import torch
from dense_motion.four_cap_transfer import build_chain, observed_pairs,load,Reject
from dense_motion.departure_forecast_data import queries
from dense_motion.crowded_pair_transfer import pack as crowd_pack


# (touching, nudge): a tabbed boundary is informative about separation; a
# nudge can reveal the separation in motion even when the boundary is hidden.
REGIMES=((False,True),(False,False),(True,True),(True,False))


@torch.inference_mode()
def pack(root,c,train):
    home=root.parent;folder=root/('train' if train else 'branches');folder.mkdir(exist_ok=True,parents=True)
    det=[load(home/'near-pair-fit',s,'near') for s in (0,1)]
    fields=('ids','rows','x','patch','y','pair','key') if train else ('ids','rows','x','patch','y','pair','anchors','owner','cap_area','event_area','region_area','cap_overlap','event_overlap')
    banks=[{k:[] for k in fields} for _ in det];bad=Counter()
    for rank in range(48 if train else 16):
        rng=np.random.default_rng(452703+100*c+rank)
        scales=(rng.uniform(.75,1.25),) if train else (.85,1.15)
        mag=rng.uniform(.35,1.) if train else (.48 if rank%2 else 1.)
        shape=('straight','bend')[(rank//2+c)%2] if train else 'branch'
        for at in range(1000):
            ident=(452 if train else 453)*1000000+c*200000+rank*1000+at
            try:
                clips={}
                for q,scale in enumerate(scales):
                    for g,(touch,nudge) in enumerate(REGIMES[:3] if train else REGIMES):
                        z=build_chain(ident,c,rank,scale,touch,4,graph=shape,nudge=nudge,nudge_scale=mag,cap_evidence=not train)
                        if g==3:np.testing.assert_array_equal(z['movies'],np.broadcast_to(z['movies'][0],z['movies'].shape))
                        clips[q,g]=(z,None if train else [queries(z,w) for w in range(8)])
                    np.testing.assert_array_equal(clips[q,0][0]['movies'][:,0],clips[q,1][0]['movies'][:,0])
                break
            except Reject as e:bad[str(e)]+=1
        else:raise RuntimeError((c,rank,bad))
        for b in banks:b['ids'].append(ident)
        for (q,g),(z,events) in clips.items():
            if q==c==rank==0:np.savez_compressed(folder/f'example-{g}.npz',movies=z['movies'],empty=z['empty'])
            for s,b in enumerate(banks):
                for w,(n,pairs,x,patch,y,known,ms) in enumerate(observed_pairs(z,det[s],return_masks=True)):
                    b['rows'].append([ident,q,g,w,n,len(pairs),known]);b['pair'].extend(pairs);b['x'].extend(x);b['patch'].extend(patch);b['y'].extend(y)
                    if train:
                        b['key'].extend([[ident,g,w] for pair in pairs]);continue
                    coords,owner,target=events[w];cap=z['cap_masks'][w]
                    anchors=np.max(np.where(ms[:,coords[:,0],coords[:,1]],np.arange(n)[:,None],-1),axis=0,initial=-1)
                    for k,v in [('anchors',anchors),('owner',owner),('cap_area',cap.sum((1,2))),('event_area',target.sum((1,2)))]:b[k].append(v)
                    for k,v in [('region_area',ms.sum((1,2))),('cap_overlap',(ms[:,None]&cap).sum((2,3))),('event_overlap',(ms[:,None]&target).sum((2,3)))]:b[k].extend(v)
        print(c,rank,ident,sum(bad.values()),flush=True)
    for s,b in enumerate(banks):np.savez_compressed(folder/f'{c}-{s}.npz',**b)
    (folder/f'cell-{c}.json').write_text(json.dumps(dict(ids=b['ids'],rejected=bad))+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('kind',choices=('train','branches','crowd'));p.add_argument('cell',type=int)
    a=p.parse_args()
    if a.kind=='crowd':crowd_pack(a.root/'crowd',a.cell,panel=454,home=a.root.parent)
    else:pack(a.root,a.cell,a.kind=='train')
