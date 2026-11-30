"""Measure native color transfer in physical branch queries and balanced hidden-stock histories."""
from pathlib import Path
from itertools import product
import argparse
import json

import numpy as np
import torch

from dense_motion.close_pair_paint_fit import DenseMotion
from dense_motion.painted_branch_score import evaluate_scene
from dense_motion.painted_stock_memory import readers, read_visits, visible_tracks
from dense_motion.covered_memory_score import score as score_memory, draws, describe
from dense_motion.appearance_lesson_fit import model
from dense_motion.four_cap_transfer import observed_pairs


def networks(root, seed, finished):
    args = dict(map_location='cpu',weights_only=True)
    det = DenseMotion().eval()
    det.load_state_dict(torch.load(root.parent/'close-pair-paint/results'/f'{seed}-crossed-6000.pt',**args))
    motion,reference = readers(root.parent,seed)
    apps = {}
    if finished:
        for arm,step in product(('familiar','varied'),(2000,8000)):
            net=model().eval();net.load_state_dict(torch.load(root/'results'/f'{seed}-{arm}-{step}.pt',**args))
            apps[f'{arm}-{step}']=net
    else:
        apps['start']=reference
    return det,motion,apps


@torch.inference_mode()
def run(root,kind,c,finished,reader_factory=networks,paints=('familiar','blue')):
    directory=root/kind/f'cell-{c}'
    ids=json.loads((directory/'manifest.json').read_text())['ids']
    nets=[reader_factory(root,s,finished) for s in (0,1)]
    rows={}
    for ident in ids:
        with np.load(directory/f'{ident}.npz') as raw:
            if kind=='memory':
                for p in paints:
                    z={k:raw[k] for k in ('empty','closed','box','hopper')};z['movies']=raw[p]
                    for s,(det,mot,apps) in enumerate(nets):
                        tracks=visible_tracks(z,det)
                        for arm,net in apps.items():
                            rows.setdefault((p,arm,s),[]).append(read_visits(z,*tracks,mot,net))
            else:
                for q,t in product(range(3),(0,1)):
                    prefix=f'{q}_{t}_';z={k:raw[prefix+k] for k in ('movies','cap_masks','empty','box','hopper','coords','owner','events')}
                    z['departures']=[raw[prefix+f'depart{w}'] for w in range(8)]
                    for s,(det,mot,apps) in enumerate(nets):
                        observations=list(observed_pairs(z,det,return_masks=True))
                        for arm,net in apps.items():
                            # Branch adoption uses only the terminal fit.
                            if arm.endswith('2000'):continue
                            v=evaluate_scene(z,z,det,mot,net,observations)
                            rows.setdefault((q,t,s,arm),[]).append(v)
    if kind=='memory':
        for p,arm in sorted({(p,a) for p,a,s in rows}):
            folder=root/'scores'/kind/f'{p}-{arm}';folder.mkdir(exist_ok=True,parents=True)
            data=list(zip(rows[p,arm,0],rows[p,arm,1],strict=True))
            np.savez_compressed(folder/f'cell-{c}.npz',ids=ids,counts=[[x[0] for x in r] for r in data],
                                locations=[[x[1] for x in r] for r in data],native=[[x[2] for x in r] for r in data])
    else:
        folder=root/'scores'/kind;folder.mkdir(exist_ok=True,parents=True)
        np.savez_compressed(folder/f'{c}-{int(finished)}.npz',ids=ids,**{'_'.join(map(str,k)):v for k,v in rows.items()})


def summary(root,finished):
    home=root/'scores';arms=['start']+([a+'-'+str(step) for a,step in product(('familiar','varied'),(2000,8000))] if finished else [])
    stats={};gates={};effects={};evidence={};layout={};rd=draws(4,16,458131)
    for paint,arm in product(('familiar','blue'),arms):
        folder=home/'memory'/f'{paint}-{arm}'
        score_memory(folder,458,root.parent)
        result=json.loads((folder/'summary.json').read_text());evidence[f'{paint}_{arm}']=result
        bank=np.load(folder/'layouts.npz')
        for s in (0,1):
            allhits=np.zeros((64,3))
            for q,k in product((0,1),(1,2,3)):
                key=f'{q}_{s}_{k}'
                a=bank[key+'_learned'].reshape(32,-1,2)
                allhits[q::2,k-1]=(abs(a-[k+1,k+2])<.5).all(2).mean(1)
            key=f'{paint}_{s}_{arm}';layout[key]=allhits.mean(1);stats[key]=describe(layout[key],rd)
            gates[key]=sum(result['gates'][f'{q}_{s}_{k}'] for q,k in product((0,1),(1,2,3)))
    if finished:
        for s in (0,1):
            diff=describe(layout[f'blue_{s}_varied-8000']-layout[f'blue_{s}_familiar-8000'],rd)
            effects[f'blue_{s}_gain']=diff
            gates[f'{s}_memory_pass']=bool(diff[0]>=.1 and diff[1]>0 and all(gates[f'{p}_{s}_varied-8000']==6 for p in ('blue','familiar')))
    for terminal in ([False,True] if finished else [False]):
        banks=[np.load(home/'branches'/f'{c}-{int(terminal)}.npz') for c in range(4)]
        ids=np.concatenate([b['ids'] for b in banks]);assert len(set(ids))==64 and (ids//1000000==457).all()
        for key in banks[0]:
            if key=='ids':continue
            vals=np.concatenate([b[key] for b in banks])
            paint,t,s,arm=key.split('_')
            hits=vals[:,:,3].all(1);layout['branch_'+key]=hits
            stats['branch_'+key]=dict(complete=describe(hits,rd),direct=describe(vals[:,:,4].mean(1),rd),
                                      masks=describe(vals[:,:,0].all(1),rd),filmed=describe(vals[:,:,11].all(1),rd))
            if terminal:
                delta=describe(hits.astype(float)-layout[f'branch_{paint}_{t}_{s}_start'],rd)
                effects['branch_'+key]=delta;gates['branch_'+key]=bool(hits.mean()>=.75 and (paint!='0' or delta[0]>=-.05))
    tag='final' if finished else 'baseline'
    (root/f'{tag}.json').write_text(json.dumps(dict(systems=stats,gates=gates,effects=effects,memory=evidence),indent=2)+'\n')
    np.savez_compressed(root/f'{tag}-layouts.npz',**layout)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--kind',choices=('branches','memory'));p.add_argument('--cell',type=int);p.add_argument('--finished',action='store_true')
    a=p.parse_args()
    if a.cell is None:summary(a.root,a.finished)
    else:run(a.root,a.kind,a.cell,a.finished)
