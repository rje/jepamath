"""Keep a learned two-site memory fixed while changing the painted stock and its detector."""
import argparse
from collections import Counter
from itertools import product
from pathlib import Path
import json
import numpy as np
import torch
from dense_motion.conditional_image_data import BLUE
from dense_motion.conditional_image_model import readers
from dense_motion.covered_assemblies import stock,visible_tracks,read_visits,load,BindingModel,model,Reject
from dense_motion.covered_memory_score import score,draws,describe
from dense_motion.close_pair_paint_fit import DenseMotion

PAINTS=('familiar','blue')
METHODS=('camera','current','crossed')


def pack(root,c,panel=455):
    folder=root/f'cell-{c}';folder.mkdir(exist_ok=True,parents=True)
    ids=[];bad=Counter()
    for rank in range(16):
        for at in range(2000):
            ident=panel*1000000+c*200000+rank*1000+(at//1000)*65000+at%1000
            try:
                zs=[stock(ident,c,rank,paint_override=p) for p in (None,BLUE)]
                np.testing.assert_array_equal(zs[0]['closed'],zs[1]['closed'])
                break
            except Reject as e:bad[str(e)]+=1
        else:raise RuntimeError((c,rank,bad))
        ids.append(ident);data={k:zs[0][k] for k in ('closed','box','hopper','empty')}
        np.testing.assert_array_equal(data['empty'],zs[1]['empty'])
        for paint,z in zip(PAINTS,zs,strict=True):data[paint]=z['movies']
        np.savez_compressed(folder/f'{ident}.npz',**data);print(c,rank,ident,sum(bad.values()),flush=True)
    (folder/'manifest.json').write_text(json.dumps(dict(ids=ids,rejected=bad))+'\n')


@torch.inference_mode()
def run(root,c,updated):
    folder=root/f'cell-{c}';home=root.parent
    ids=json.loads((folder/'manifest.json').read_text())['ids'];nets={}
    procedures=('crossed',) if updated else ('camera','current')
    for s in (0,1):
        if updated:
            det=DenseMotion().eval();det.load_state_dict(torch.load(home/'close-pair-paint/results'/f'{s}-crossed-6000.pt',map_location='cpu',weights_only=True))
        else:det=load(home/'near-pair-fit',s,'near')
        stable=readers(home,s);nets[s]=dict(det=det,current=stable,crossed=stable)
        if not updated:
            w=torch.load(home/'camera-exposure/results'/f'{s}-mixed.pt',map_location='cpu',weights_only=True)
            m=BindingModel('raw').eval();a=model().eval();m.load_state_dict(w['motion']);a.load_state_dict(w['appearance']);nets[s]['camera']=(m,a)
    data={(p,n):[] for p,n in product(PAINTS,procedures)}
    for ident in ids:
        with np.load(folder/f'{ident}.npz') as f:
            for paint in PAINTS:
                z={k:f[k] for k in ('closed','empty','box','hopper')};z['movies']=f[paint]
                tracks=[visible_tracks(z,nets[s]['det']) for s in (0,1)]
                for arm in procedures:data[paint,arm].append([read_visits(z,*tracks[s],*nets[s][arm]) for s in (0,1)])
    for (paint,arm),rows in data.items():
        dest=root/f'{paint}-{arm}';dest.mkdir(exist_ok=True)
        np.savez_compressed(dest/f'cell-{c}.npz',ids=ids,counts=[[v[0] for v in y] for y in rows],locations=[[v[1] for v in y] for y in rows],native=[[v[2] for v in y] for y in rows])


def summarize(root,finished):
    stats={};effects={};rd=draws(4,8,455732)
    for paint in PAINTS:
        for arm in (METHODS if finished else METHODS[:2]):
            dest=root/f'{paint}-{arm}';score(dest,455,root.parent)
            z=json.loads((dest/'summary.json').read_text());stats[f'{paint}_{arm}']=z
            if arm!='crossed':continue
            candidate=np.load(dest/'layouts.npz');old=np.load(root/f'{paint}-current/layouts.npz');np.testing.assert_array_equal(candidate['ids'],old['ids'])
            for q,s,k in product((0,1),(0,1),(1,2,3)):
                key=f'{q}_{s}_{k}_learned'
                def both(p):return (abs(p[key].reshape(32,-1,2)-[k+1,k+2])<.5).all(2).mean(1)
                effects[f'{paint}_{key}']=describe(both(candidate)-both(old),rd)
    name='final' if finished else 'baseline'
    (root/f'{name}.json').write_text(json.dumps(dict(results=stats,effects=effects),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--cell',type=int);p.add_argument('--render',action='store_true');p.add_argument('--finished',action='store_true');a=p.parse_args()
    if a.render:pack(a.root,a.cell)
    elif a.cell is not None:run(a.root,a.cell,a.finished)
    else:summarize(a.root,a.finished)
