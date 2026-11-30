"""Evaluate the fixed data-by-updates comparison on training and independent layouts."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch

from dense_motion.local_data_scaling import PANELS,paths
from dense_motion.neighbor_context import Reader,MOTIONS
from dense_motion.neighbor_context_score import score_layouts
from dense_motion.passive_contact_score import load_reader

NAMES=('wider','192-8000','192-24000','576-8000','576-24000')


def assess(root,panel):
    home=root.parent;heads={};n=64 if panel==532 else 96
    for s in (0,1):
        heads[s,'wider']=load_reader(home/'additional-removal-lessons/results'/f'{s}-extra-8000.pt')
        for arm in NAMES[1:]:
            ck=torch.load(root/'results'/f'{s}-{arm}.pt',map_location='cpu',weights_only=True)
            net=Reader(len(ck['center']),False);net.load_state_dict(ck);heads[s,arm]=net.eval()
    def predict(s,x,adj):
        return [heads[s,'wider'](x),*[heads[s,arm](x[None],adj)[0] for arm in NAMES[1:]]]
    scores,verified=score_layouts(panel,n,len(NAMES),lambda m:paths(home,panel,m),predict)
    boot=np.random.default_rng(panel).integers(n,size=(10000,n));stats={}
    for m,s,q in np.ndindex(2,2,2):
        arr=scores[:,m,s,q].astype(int);out=dict(complete=arr.sum(0).tolist())
        for label,i,j in (('over_wider',4,0),('more_data_24k',4,2),('more_data_8k',3,1),('more_steps_192',2,1),('more_steps_576',4,3)):
            diff=arr[:,i]-arr[:,j]
            out[label]=[int(diff.sum()),*np.quantile(diff[boot].sum(1),[.025,.975]).tolist()]
        stats[f'{MOTIONS[m]}_{s}_{q}']=out
    practical=min(verified)>=(61 if n==64 else 90)
    for s in (0,1):
        v=stats[f'lateral_{s}_1']
        practical &= min(v['over_wider'][0],v['more_data_24k'][0])>=6 and v['more_data_24k'][1]>0
        for k in (f'radial_{s}_1',f'lateral_{s}_0'):
            practical &= min(stats[k]['over_wider'][0],stats[k]['more_data_24k'][0])>=-3
    absolute=(scores[:,:,:,:,4].sum(0)>=.75*n).all()
    results=dict(panel=panel,verified=verified.tolist(),layouts=n,order=NAMES,systems=stats,practical=bool(practical),
                 absolute=bool(absolute),qualifies=bool(practical and (panel!=532 or absolute)))
    if panel==512:
        with np.load(home/'neighboring-motion/512-layouts.npz') as old:
            np.testing.assert_array_equal(old['complete'][:,:,:,:,0],scores[:,:,:,:,0])
            results['repeated_192_8k_layout_disagreements']=(old['complete'][:,:,:,:,1]!=scores[:,:,:,:,1]).sum(0).tolist()
    np.savez_compressed(root/f'{panel}-layouts.npz',complete=scores)
    (root/f'{panel}.json').write_text(json.dumps(results,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('panel',type=int,choices=(*PANELS,512,532));a=p.parse_args()
    assess(a.root,a.panel)
