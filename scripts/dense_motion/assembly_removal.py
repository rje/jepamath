"""Measure an actual removal at both endpoints, independently detecting surviving objects."""
import argparse
from collections import Counter
from pathlib import Path
import json
import numpy as np
import torch
from dense_motion.three_cap_assembly import build,load,partition,window,Reject
from dense_motion.crowded_binding_data import candidates
from dense_motion.assembly_score import components,models
from dense_motion.direction_curriculum_score import batch_scores
from learned_contributions.evaluate import draws
from motion_grouping.analyze import describe

TOTALS=np.array([1,2,2,3])
SOURCE=np.repeat(np.arange(4),TOTALS)


@torch.inference_mode()
def render(root,c):
    nets=[load(root.parent/'near-pair-fit',s,'near') for s in (0,1)]
    ids=[];rejections=Counter();arrays={}
    for rank in range(16):
        for at in range(1000):
            ident=423000000+c*200000+rank*1000+at
            try:z=[build(ident,c,rank,scale=q,matched=True,with_removals=True) for q in (.85,1.15)];break
            except Reject as e:rejections[str(e)]+=1
        else:raise RuntimeError((c,rank,rejections))
        ids.append(ident)
        for q,view in enumerate(z):
            if rank==0:np.savez_compressed(root/f'example-{c}-{q}.npz',movies=view['movies'],after_movies=view['after_movies'],empty=view['empty'])
            movies=np.concatenate([view['movies'],view['after_movies']])
            frames=movies.reshape(-1,128,128,3)
            delta=abs(frames.astype(np.int16)-view['empty']).max(-1)>10
            for s,net in enumerate(nets):
                regions=[]
                for logits,ch in zip(net(torch.from_numpy(frames)).numpy(),delta,strict=True):
                    m=partition(logits,window(view))[0]
                    m=m[(m&ch).sum((1,2))>=.5*m.sum((1,2))]
                    regions.append(np.array([np.argwhere(v).mean(0) for v in m]).reshape(-1,2))
                p=np.full((len(frames),max(map(len,regions)),2),np.nan)
                for t,pts in enumerate(regions):p[t,:len(pts)]=pts
                arrays[f'{rank}_{q}_{s}']=p.reshape(12,5,-1,2)
    np.savez_compressed(root/f'cell-{c}.npz',ids=ids,**arrays)
    (root/f'render-{c}.json').write_text(json.dumps(dict(rejected=rejections))+'\n')


def score(root,lesson=False):
    out={};records={};gates={}
    for s in (0,1):
        nets=models(root.parent,s,False,lesson=lesson)
        from dense_motion.binding_curves_fit import BindingModel
        net=BindingModel('raw').eval()
        net.load_state_dict(torch.load(root.parent/'assembly-lesson/start'/f'{s}-raw-100000.pt',map_location='cpu',weights_only=True))
        nets['raw_start']=net
        for q in (0,1):
            xs=[];blocks=[];ids=[]
            for c in range(4):
                z=np.load(root/f'cell-{c}.npz')
                ids.extend(z['ids'])
                for rank in range(16):
                    for clip in z[f'{rank}_{q}_{s}']:
                        n,pairs,x=candidates(clip,16)
                        blocks.append((n,pairs,len(xs)));xs.extend(x)
            assert len(set(ids))==64 and all(i//1000000==423 for i in ids)
            for name,model in {**nets,'native_regions':None}.items():
                scores=batch_scores(model,np.array(xs)) if model is not None else np.ones(len(xs))
                pred=[]
                for n,pairs,off in blocks:
                    edges=[e for e,v in zip(pairs,scores[off:off+len(pairs)],strict=True) if v<.5]
                    pred.append(components(n,edges)[0])
                p=np.array(pred).reshape(64,12);pre=p[:,SOURCE];post=p[:,4:];truth=TOTALS[SOURCE]
                pre_ok=pre==truth;post_ok=post==truth-1;dec=pre-post==1
                key=f'{s}_{q}_{name}';records[key]=p;rd=draws(4,16,423889)
                entry=out[key]=dict(all_removals=describe((pre_ok&post_ok).all(1),rd))
                for t in (1,2,3):
                    mask=truth==t
                    for metric,hit in [('before',pre_ok),('after',post_ok),('both',pre_ok&post_ok),('decrement',dec)]:
                        entry[f'{metric}_{t}']=describe(hit[:,mask].mean(1),rd)
                gates[key]=bool(entry['all_removals'][0]>=.75 and all(entry[f'{m}_{t}'][0]>=.85 for m in ('both','decrement') for t in (1,2,3)))
            records['ids']=ids
    name='lesson' if lesson else 'initial'
    np.savez_compressed(root/f'{name}-layouts.npz',**records)
    (root/f'{name}-results.json').write_text(json.dumps(dict(systems=out,gates=gates),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--camera',type=int);p.add_argument('--lesson',action='store_true')
    a=p.parse_args()
    if a.camera is not None:render(a.root,a.camera)
    else:score(a.root,a.lesson)
