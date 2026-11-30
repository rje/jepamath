"""Check whether an observed path of foreground survives between two native cap centers."""
from pathlib import Path
from itertools import product
import argparse
import json
import numpy as np
import torch
from scipy.ndimage import label
from dense_motion.painted_appearance_score import networks as parent_readers,run as memory_run
from dense_motion.mixed_paint_parts import evaluate as branch_run
from dense_motion.mixed_paint_lesson_score import PAINTS
from dense_motion.covered_memory_score import score,describe,draws


def spans(mask):
    components,_=label(mask,structure=np.ones((3,3),int))
    left=components[7:9,2:4];right=components[7:9,20:22]
    return bool(((left.ravel()[:,None]==right.ravel())&(left.ravel()[:,None]!=0)).any())


class Rule(torch.nn.Module):
    def __init__(self,motion_only=False):
        super().__init__();self.motion_only=motion_only

    def forward(self,x):
        if self.motion_only:return x.new_full((len(x),1),-12.)
        masks=(x[:,3:].abs().amax(dim=1)>10/32).numpy()
        decisions=np.array([-12. if spans(m) else 12. for m in masks],np.float32)
        return torch.from_numpy(decisions[:,None])


def factory(study,s,_):
    det,mot,_=parent_readers(study.parent/'painted-appearance',s,False)
    return det,mot,{'path':Rule(),'motion':Rule(True)}


def run(root,kind,cell):
    study=root.parent/'mixed-paint-lesson'
    # Reuse native films by symlink, but write all control scores in their own tree.
    root.mkdir(parents=True,exist_ok=True)
    if kind=='memory':
        if not (root/'memory').is_dir():
            try:(root/'memory').symlink_to(study/'memory',target_is_directory=True)
            except FileExistsError:pass
        memory_run(root,'memory',cell,False,factory,PAINTS)
    else:
        dest=root/'branches';dest.mkdir(parents=True,exist_ok=True)
        target=dest/f'cell-{cell}'
        if not target.exists():target.symlink_to(study/'branches'/target.name,target_is_directory=True)
        branch_run(dest,cell,False,[factory(study,s,False) for s in (0,1)])


def summarize(root):
    rd=draws(4,16,461231);out={};obs={}
    for p,a in product(PAINTS,('path','motion')):
        folder=root/'scores/memory'/f'{p}-{a}';score(folder,462,root.parent)
        out[p+'_'+a]=json.loads((folder/'summary.json').read_text())
    banks=[np.load(root/'branches'/f'pred-{c}-0.npz') for c in range(4)]
    ids=np.concatenate([b['ids'] for b in banks]);assert len(set(ids))==64 and (ids//1000000==461).all()
    for s,t,a in product((0,1),(0,1),('path','motion')):
        data=np.stack([np.concatenate([b[f'{s}_{t}_{p}_{a}'] for b in banks]) for p in range(4)],axis=1)
        for g,sl in [('uniform',slice(0,2)),('mixed',slice(2,4))]:
            x=data[:,sl]
            obs[f'{s}_{t}_{a}_{g}']=dict(complete=describe(x[:,:,:,3].all(2).mean(1),rd),
                queries=describe(x[:,:,:,4].mean((1,2)),rd),direct_counts=describe((x[:,:,:,1]==x[:,:,:,2]).mean((1,2)),rd))
    (root/'summary.json').write_text(json.dumps(dict(memory=out,branches=obs),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--kind',choices=('memory','branches'));p.add_argument('--cell',type=int);a=p.parse_args()
    if a.cell is None:summarize(a.root)
    else:run(a.root.resolve(),a.kind,a.cell)
