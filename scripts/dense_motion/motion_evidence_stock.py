"""Apply frozen motion readers to the same openings and memory visits on stock panel 492."""
import argparse
import gzip
import json
import pickle
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import binary_dilation

from dense_motion.stock_direction_evidence import (
    PAINTS, excursions, model, networks, window, locations, changed_masks, observe, components, memory_score, appearance_model,
)
from dense_motion.motion_evidence_held import load
from dense_motion.binding_curves_fit import BindingModel
from dense_motion.direction_curriculum_score import batch_scores


@torch.inference_mode()
def cache(root,c):
    home=root.parent
    source=home/'stock-direction-492'
    bank=source/'memory'/f'cell-{c}'
    ids=json.loads((bank/'manifest.json').read_text())['ids']
    cuts=json.loads((home/'center-readout-481/thresholds.json').read_text())
    readers=[(load(model(),home/'repaint-centers/results'/f'{s}-varied-2000.pt'),cuts[str(s)]['centroid']['threshold'],
              networks(home/'mixed-paint-lesson',s,False)[1],load(appearance_model(),home/'direct-connection-489/results'/f'{s}-colift-8000.pt')) for s in (0,1)]
    ref={(q,d):np.load(source/f'{color}-{d}-1-0'/f'cell-{c}.npz')['counts'] for q,color in enumerate(PAINTS) for d in (0,1)}
    records=[]
    for index,ident in enumerate(ids):
        with np.load(bank/f'{ident}.npz') as f:
            keep=window(dict(box=f['box'],hopper=f['hopper']))
            closed,empty=f['closed'],f['empty']
            for q,color in enumerate(PAINTS):
                seq=[closed]
                for frames in f[color].reshape(8,5,128,128,3):
                    seq.extend(frames[[0,1,2,3,4,3,2,1,0]])
                    seq.append(closed)
                visits=excursions(np.stack(seq),closed)
                assert len(visits)==8
                for v,(clip,xy) in enumerate(visits):
                    frames=clip[:5]
                    changed=(abs(frames.astype(np.int16)-closed).max(-1)>10).any(0)
                    zone=keep & binary_dilation(changed,structure=np.ones((3,3),bool),iterations=2)
                    for s,(mark,cut,mot,app) in enumerate(readers):
                        heat=mark(torch.from_numpy(frames))[:,0].sigmoid().numpy()
                        masks=[changed_masks(im,empty,zone,locations(h,keep,'centroid',cut)) for im,h in zip(frames,heat)]
                        for d in (0,1):
                            stride=1 if d==0 else -1
                            a=observe(frames[::stride],empty,masks[::stride],mot,app)
                            count=components(a['n'],a['pairs'][a['appearance'] & (a['motion']<.5)])[0]
                            assert count==ref[q,d][index,s,v]
                            records.append((index,s,q,d,v,a['n'],a['pairs'],a['features'],a['appearance']))
        print(c,ident,flush=True)
    with gzip.open(root/f'{c}.pkl.gz','wb',compresslevel=1) as f:
        pickle.dump(records,f,protocol=5)


@torch.inference_mode()
def score(root):
    home=root.parent
    stats={}
    for c in range(4):
        with gzip.open(root/f'{c}.pkl.gz','rb') as f:
            records=pickle.load(f)
        for name in ('shared','evidence'):
            out=np.full((4,2,16,2,8),-1,int)
            for s in (0,1):
                net=load(BindingModel('raw'),home/'motion-evidence-496/results'/f'{s}-{name}-8000.pt')
                rr=[a for a in records if a[1]==s]
                prob=batch_scores(net,np.concatenate([a[7] for a in rr]))
                offset=0
                for i,_,q,d,v,k,pairs,x,app in rr:
                    join=app & (prob[offset:offset+len(x)]<.5)
                    out[q,d,i,s,v]=components(k,pairs[join])[0]
                    offset+=len(x)
                assert offset==len(prob)
            assert (out>=0).all()
            for q,color in enumerate(PAINTS):
                for d in (0,1):
                    dest=root/f'{color}-{d}-{name}'
                    dest.mkdir(exist_ok=True)
                    with np.load(home/'stock-direction-492'/f'{color}-{d}-1-0'/f'cell-{c}.npz') as z:
                        np.savez_compressed(dest/f'cell-{c}.npz',ids=z['ids'],counts=out[q,d],locations=z['locations'])
    for q,color in enumerate(PAINTS):
        for d in (0,1):
            for name in ('shared','evidence'):
                dest=root/f'{color}-{d}-{name}'
                memory_score(dest,492,home)
                z=json.loads((dest/'summary.json').read_text())
                a=np.concatenate([np.load(dest/f'cell-{c}.npz')['counts'] for c in range(4)])
                for s in (0,1):
                    hits=a[:,s]==np.tile([1,2,2,3],2)
                    stats[f'{s}_{q}_{d}_{name}']=dict(all_visits=int(hits.all(1).sum()),visit=float(hits.mean()),
                        gates=sum(z['gates'][f'{j}_{s}_{k}'] for j in (0,1) for k in (1,2,3)))
    (root/'final.json').write_text(json.dumps(stats,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--cell',type=int)
    a=p.parse_args()
    if a.cell is None:
        score(a.root)
    else:
        cache(a.root,a.cell)
