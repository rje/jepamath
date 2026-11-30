"""Replay the independent four-paint scenes through existing motion-trained detectors."""
import argparse
from pathlib import Path
import json
import numpy as np
import torch
from dense_motion.color_permutation_detection import PAINTS,build,load,partition,window,match,describe,draws


@torch.inference_mode()
def cell(root,c):
    home=root.parent;panel=home/'color-permutation-detection'
    ids=json.loads((panel/f'cell-{c}.json').read_text())['ids']
    source={'current':('near-pair-fit','near'),'paint':('paint-diversity','paint'),'replay':('paint-diversity','replay')}
    nets={(s,key):load(home/folder,s,name) for s in (0,1) for key,(folder,name) in source.items()};out={}
    for rank,ident in enumerate(ids):
        for tag,color in PAINTS.items():
            z=build(ident,c,rank,direction=1,balanced=True,paint_override=color,all_poses=True)
            frames=z['movies3'][-1,[0,4]]
            truth=z['all_physical3'][-1,[0,4]]
            for (s,key),net in nets.items():
                results=[]
                for t,p in enumerate(net(torch.from_numpy(frames)).numpy()):
                    ms=partition(p,window(z))[0];ch=abs(frames[t].astype(int)-z['empty']).max(-1)>10
                    ms=ms[(ms&ch).sum((1,2))>=.5*ms.sum((1,2))]
                    results.append(match(ms,truth[t]))
                    if s==c==rank==t==0:np.savez_compressed(root/f'example-{tag}-{key}.npz',frame=frames[t],truth=truth[t],ms=ms)
                out.setdefault(f'{s}_{tag}_{key}',[]).append(results)
    np.savez_compressed(root/f'cell-{c}.npz',ids=ids,**out)


def score(root):
    files=[np.load(root/f'cell-{c}.npz') for c in range(4)]
    data={k:np.concatenate([f[k] for f in files]) for k in files[0]}
    rd=draws(4,16,448911);prior=np.load(root.parent/'color-permutation-detection/layouts.npz');stats={};gates={};effects={};hits={}
    np.testing.assert_array_equal(data['ids'],prior['ids'])
    for s in (0,1):
        for tag in PAINTS:
            for arm in ('current','replay','paint'):
                k=f'{s}_{tag}_{arm}';m=data[k]
                if arm=='current':
                    for t in (0,1):np.testing.assert_array_equal(m[:,t],prior[f'{s}_{tag}_native_{t}'])
                hit=hits[k]=((m[:,:,0]==6)&(m[:,:,1]==0)).all(1)
                stats[k]=dict(joint=describe(hit,rd),recall=describe(m[:,:,0].mean(1)/6,rd),extras=describe(m[:,:,1].mean(1),rd))
            for other in ('replay','current'):
                effects[f'{s}_{tag}_vs_{other}']=describe(hits[f'{s}_{tag}_paint'].astype(float)-hits[f'{s}_{tag}_{other}'],rd)
        gates[s]=bool(all(stats[f'{s}_{tag}_paint']['joint'][0]>=.75 for tag in ('familiar','blue','magenta')) and effects[f'{s}_familiar_vs_current'][0]>=-.05)
    np.savez_compressed(root/'layouts.npz',**data);(root/'results.json').write_text(json.dumps(dict(systems=stats,gates=gates,effects=effects),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--cell',type=int);a=p.parse_args()
    if a.cell is None:score(a.root)
    else:cell(a.root,a.cell)
