"""Evaluate observed-empty-tray alternatives to learned region proposals on identical footage."""
import argparse
from itertools import product
from pathlib import Path
import json
import numpy as np
import torch

from dense_motion.color_detection_trace import match
from dense_motion.four_cap_transfer import pairs_from_masks,window
from dense_motion.painted_branch_score import evaluate_scene,readers,draws,describe
from palette_transfer.components import masks


def regions(im,empty,keep,split):
    changed=np.abs(im.astype(np.int16)-empty).max(-1)>10
    return masks(changed&keep,split=split)


@torch.inference_mode()
def score(root,c):
    home=root.parent
    with np.load(home/'close-pair-paint/held'/f'{c}.npz') as src:
        ids=src['ids'];ims=src['frames'];empty=src['empty'];keep=src['keep'];truth=src['truth'];paints=src['paints']
    out={'crowd_ids':ids}
    for split,arm in [(False,'direct'),(True,'eroded')]:
        for j,paint in enumerate(paints):
            res=[]
            for ix in range(16):
                res.append([match(regions(ims[ix,j,t],empty[ix],keep[ix],split),truth[ix,j,t]) for t in (0,1)])
            out[f'crowd_{paint}_{arm}']=res
    folder=home/'painted-branch'/f'cell-{c}'
    ids=json.loads((folder/'manifest.json').read_text())['ids'];out['branch_ids']=ids
    nets=[readers(home,s) for s in (0,1)]
    for ident in ids:
        with np.load(folder/f'{ident}.npz') as src:
            scenes={}
            for q,t in product((0,1),repeat=2):
                pre=f'{q}_{t}_';z={k:src[pre+k] for k in ('movies','cap_masks','empty','box','hopper','coords','owner','events')}
                z['departures']=[src[pre+f'depart{w}'] for w in range(8)];scenes[q,t]=z
                for split,arm in [(False,'direct'),(True,'eroded')]:
                    ms=[regions(im,z['empty'],window(z),split) for im in z['movies'].reshape(-1,128,128,3)]
                    # Both seeds receive identical fixed regions and use their own
                    # frozen grouping weights. Neither count nor physical labels select a mask.
                    for s,(mot,app) in enumerate(nets):
                        observations=pairs_from_masks(z,ms,return_masks=True)
                        v=evaluate_scene(z,scenes[0,t],None,mot,app,observations=observations)
                        out.setdefault(f'branch_{q}_{t}_{arm}_{s}',[]).append(v)
    np.savez_compressed(root/f'cell-{c}.npz',**out)


def aggregate(root):
    fs=[np.load(root/f'cell-{c}.npz') for c in range(4)]
    data={k:np.concatenate([z[k] for z in fs]) for k in fs[0]}
    current=np.load(root.parent/'close-pair-paint/baseline-layouts.npz');branch=np.load(root.parent/'painted-branch/baseline-layouts.npz')
    np.testing.assert_array_equal(current['ids'],data['crowd_ids']);np.testing.assert_array_equal(branch['ids'],data['branch_ids'])
    rd=draws(4,16,451307);stats={};pairs={}
    def compare(key,a,b):
        stats[key]=describe(a,rd);pairs[key]=dict(both=int((a&b).sum()),control_only=int((a&~b).sum()),learned_only=int((~a&b).sum()),neither=int((~a&~b).sum()),difference=describe(a.astype(float)-b,rd))
    for k,x in data.items():
        if k.startswith('crowd_') and k!='crowd_ids':
            _,paint,arm=k.split('_')
            hits=((x[:,:,0]==6)&(x[:,:,1]==0)).all(1)
            for s in (0,1):
                y=current[f'{s}_{paint}_current'];compare(k+f'_{s}',hits,((y[:,:,0]==6)&(y[:,:,1]==0)).all(1))
        elif k.startswith('branch_') and k!='branch_ids':
            _,q,t,arm,s=k.split('_')
            for n,col in [('caps',0),('native_members',3),('departure_members',11)]:
                hits=x[:,:,col].all(1);compare(k+'_'+n,hits,branch[f'{s}_{q}_{t}_current_'+n].astype(bool))
    np.savez_compressed(root/'layouts.npz',**data);(root/'summary.json').write_text(json.dumps(dict(systems=stats,paired=pairs),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--cell',type=int);a=p.parse_args()
    if a.cell is None:aggregate(a.root)
    else:score(a.root,a.cell)
