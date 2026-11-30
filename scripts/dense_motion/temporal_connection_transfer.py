"""Freeze independent two-site stock clips and recreate historical test inputs at all five times."""
import argparse
from itertools import product
from pathlib import Path
import json
import numpy as np
import torch
from dense_motion.temporal_connection_data import encode,freeze_scene,networks,patches,batch_scores
from dense_motion.covered_assemblies import visible_tracks,candidates
from dense_motion.two_groups_score import tracks
from dense_motion.mixed_paint_lesson_score import PAINTS
from dense_motion.four_cap_transfer import build_chain,load
from dense_motion.departure_forecast_data import collect


def visit_features(movie,empty,loc,app,mot):
    n,pairs,x=candidates(loc,16)
    if not pairs:return n,pairs,[],[],[]
    every,seen=tracks(loc);first=patches(every[0],pairs,movie[0],empty);raw=[];valid=[]
    for i,(a,b) in enumerate(pairs):
        ok=seen[:5,a]&seen[:5,b];assert ok[0]
        raw.extend([patches(every[t],[pairs[i]],movie[t],empty)[0] if t and ok[t] else first[i] for t in range(5)])
        valid.append(ok)
    obs=encode(app,raw).reshape(-1,5,49);motion=batch_scores(mot,np.array(x))
    return n,pairs,motion,obs,valid


@torch.inference_mode()
def stocks(root,c,reverse=False):
    dest=root/('reverse-stock-features' if reverse else 'stock-features');dest.mkdir(exist_ok=True,parents=True)
    folder=root/'memory'/f'cell-{c}';ids=json.loads((folder/'manifest.json').read_text())['ids']
    nets=[networks(root.parent/'mixed-paint-lesson',s,False) for s in (0,1)]
    banks=[dict(ids=ids,rows=[],pair=[],features=[],available=[],motion=[],xy=[]) for _ in nets]
    for ident in ids:
        with np.load(folder/f'{ident}.npz') as raw:
            z={k:raw[k] for k in ('box','hopper','closed','empty')}
            for p,name in enumerate(PAINTS):
                movie=raw[name]
                z['movies']=movie[:,:,::-1].copy() if reverse else movie
                clips=z['movies'].reshape(8,5,128,128,3)
                for s,(det,mot,apps) in enumerate(nets):
                    b=banks[s];tr,_,xy=visible_tracks(z,det)
                    for o,v in enumerate(tr):
                        n,pairs,m,obs,valid=visit_features(clips[o],z['empty'],v,apps['start'],mot)
                        b['rows'].append([ident,p,o,n,len(pairs)]);b['pair'].extend(pairs);b['xy'].append(xy[o])
                        b['motion'].extend(m);b['features'].extend(obs);b['available'].extend(valid)
    for s,b in enumerate(banks):np.savez_compressed(dest/f'{c}-{s}.npz',**b)


@torch.inference_mode()
def legacy(root,c,family):
    home=root.parent;kind=home/('departure-forecast' if family=='query' else 'five-cap-transfer')/'held'
    dest=root/family;dest.mkdir(exist_ok=True,parents=True)
    old=[np.load(kind/f'{c}-{s}.npz') for s in (0,1)];ids=old[0]['ids']
    nets=[(load(home/'near-pair-fit',s,'near'),*networks(home/'mixed-paint-lesson',s,False)[1:]) for s in (0,1)]
    banks=[dict(ids=ids,rows=[],pair=[],features=[],available=[],motion=[],y=[]) for s in (0,1)]
    for rank,ident in enumerate(ids):
        if family=='query':clips={key:z for key,(z,_) in collect(int(ident),c,rank).items()}
        else:clips={(q,t,n):build_chain(int(ident),c,rank,(.85,1.15)[q],t,n,paired_five=True) for q,t,n in product((0,1),(0,1),(4,5))}
        for key,z in clips.items():
            for s,(det,mot,apps) in enumerate(nets):
                b=banks[s]
                for w,(n,pairs,m,y,known,_,avail,obs) in enumerate(freeze_scene(z,det,mot,apps['start'])):
                    b['rows'].append([ident,*key,w,n,len(pairs),known]);b['pair'].extend(pairs);b['motion'].extend(m);b['y'].extend(y)
                    if pairs:b['features'].extend(obs);b['available'].extend(avail)
        print(c,family,rank,int(ident),flush=True)
    for s,b in enumerate(banks):
        for k in ('ids','rows','pair','y'):np.testing.assert_array_equal(b[k],old[s][k])
        for k in old[s]:
            if k not in b and k not in ('x','patch'):b[k]=old[s][k]
        np.savez_compressed(dest/f'{c}-{s}.npz',**b)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('kind',choices=('memory','query','length'));p.add_argument('cell',type=int);a=p.parse_args()
    if a.kind=='memory':stocks(a.root,a.cell)
    else:legacy(a.root,a.cell,a.kind)
