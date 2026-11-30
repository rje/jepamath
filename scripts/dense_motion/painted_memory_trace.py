"""Factorially replace incoming tracks and appearance patches at fixed blue excursion locations."""
import argparse
from itertools import product
from pathlib import Path
import json
import numpy as np
import torch
from dense_motion.painted_stock_memory import DenseMotion,readers,visible_tracks,read_visits,score

REPAIRS=('native','tracks','patch','both')


@torch.inference_mode()
def run(root,c):
    home=root.parent;study=home/'painted-stock-memory';folder=study/f'cell-{c}'
    ids=json.loads((folder/'manifest.json').read_text())['ids'];nets={}
    for s in (0,1):
        net=DenseMotion().eval();net.load_state_dict(torch.load(home/'close-pair-paint/results'/f'{s}-crossed-6000.pt',map_location='cpu',weights_only=True))
        nets[s]=(net,*readers(home,s))
    data={k:[] for k in REPAIRS}
    for ident in ids:
        with np.load(folder/f'{ident}.npz') as f:
            z={k:f[k] for k in ('closed','empty','hopper','box')};colors=[dict(z,movies=f[p]) for p in ('blue','familiar')]
            by={k:[] for k in data}
            for s,(det,mot,app) in nets.items():
                blue,orig=[visible_tracks(scene,det) for scene in colors]
                for k,it,ip in [('native',blue,blue),('tracks',orig,blue),('patch',blue,orig),('both',orig,orig)]:
                    by[k].append(read_visits(z,it[0],ip[1],blue[2],mot,app))
            for k in data:data[k].append(by[k])
    for k,rows in data.items():
        dest=root/k;dest.mkdir(exist_ok=True);pred=np.array([[v[0] for v in y] for y in rows]);xy=np.array([[v[1] for v in y] for y in rows]);n=np.array([[v[2] for v in y] for y in rows])
        if k in ('native','both'):
            prior=np.load(study/(('blue' if k=='native' else 'familiar')+'-crossed')/f'cell-{c}.npz')
            np.testing.assert_array_equal(pred,prior['counts']);np.testing.assert_array_equal(n,prior['native'])
        np.testing.assert_array_equal(xy,np.load(study/'blue-crossed'/f'cell-{c}.npz')['locations'])
        np.savez_compressed(dest/f'cell-{c}.npz',ids=ids,counts=pred,locations=xy,native=n)


def summary(root):
    out={}
    for k in REPAIRS:
        score(root/k,455,root.parent);out[k]=json.loads((root/k/'summary.json').read_text())
    prior=json.loads((root.parent/'painted-stock-memory/final.json').read_text())['results']['blue_crossed']
    assert prior==out['native']
    (root/'trace.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--cell',type=int);a=p.parse_args()
    if a.cell is None:summary(a.root)
    else:run(a.root,a.cell)
