"""Localize paint sensitivity in a frozen physical-grouping reader at native blue track centers."""
import argparse
from pathlib import Path
import json
import numpy as np
import torch
from dense_motion.covered_assemblies import visible_tracks,candidates,patches,patch_scores,batch_scores,components
from dense_motion.painted_appearance_score import networks
from dense_motion.covered_memory_score import score

ARMS=('native','familiar_middle','familiar_ends','familiar_all','empty_ends','empty_middle')


def interventions(blue,reference):
    np.testing.assert_array_equal(blue[:,3:],reference[:,3:])
    middle=np.arange(24)[None,None,None,:]
    middle=(middle>=8)&(middle<16)
    empty=blue[:,3:]
    patches={}
    for name,source,condition in [('familiar_middle',reference[:,:3],middle),('familiar_ends',reference[:,:3],~middle),
                                  ('empty_middle',empty,middle),('empty_ends',empty,~middle)]:
        changed=np.where(condition,source,blue[:,:3])
        patches[name]=np.concatenate((changed,empty),axis=1)
    patches.update(native=blue,familiar_all=reference)
    diff=(blue[:,:3]!=reference[:,:3]).any(1)
    return patches,np.array([len(diff),diff[:,:,8:16].sum(),diff[:,:,:8].sum()+diff[:,:,16:].sum()])


@torch.inference_mode()
def run(root,cell):
    home=root.parent;study=home/'painted-appearance';folder=study/'memory'/f'cell-{cell}'
    ids=json.loads((folder/'manifest.json').read_text())['ids'];nets=[networks(study,s,True) for s in (0,1)]
    rows={a:[] for a in ARMS};changes=[]
    for ident in ids:
        with np.load(folder/f'{ident}.npz') as f:
            z={k:f[k] for k in ('box','hopper','closed','empty')};z['movies']=f['blue'];familiar=f['familiar'].reshape(8,5,128,128,3)[:,0]
        curr={a:[] for a in ARMS};notes=[]
        for det,mot,apps in nets:
            tracks,starts,xy=visible_tracks(z,det);pred={a:[] for a in ARMS};native=[];delta=[]
            for o,track in enumerate(tracks):
                n,pairs,x=candidates(track,16);native.append(n)
                if pairs:
                    blue,ref=[np.array(patches(track[0],pairs,img,z['empty'])) for img in (starts[o],familiar[o])]
                    variants,note=interventions(blue,ref)
                    scores=patch_scores(apps['varied-8000'],np.concatenate([variants[a] for a in ARMS]),'full').reshape(len(ARMS),-1)
                    motion=batch_scores(mot,np.array(x))<.5
                    votes=(scores<.5)&motion
                else:
                    votes=[[] for _ in ARMS];note=[0,0,0]
                delta.append(note)
                for name,yes in zip(ARMS,votes,strict=True):
                    pred[name].append(components(n,[pair for pair,ok in zip(pairs,yes,strict=True) if ok])[0])
            for name in ARMS:curr[name].append((pred[name],xy,native))
            notes.append(delta)
        changes.append(notes)
        for name in ARMS:rows[name].append(curr[name])
    np.savez_compressed(root/f'changes-{cell}.npz',ids=ids,changes=changes)
    for name,obs in rows.items():
        dest=root/name;dest.mkdir(parents=True,exist_ok=True)
        data=dict(ids=ids,counts=[[v[0] for v in row] for row in obs],locations=[[v[1] for v in row] for row in obs],native=[[v[2] for v in row] for row in obs])
        np.savez_compressed(dest/f'cell-{cell}.npz',**data)
        if name=='native':
            old=np.load(study/'scores/memory/blue-varied-8000'/f'cell-{cell}.npz')
            for k,val in data.items():np.testing.assert_array_equal(val,old[k])


def summarize(root):
    stats={}
    for name in ARMS:
        score(root/name,458,root.parent)
        stats[name]=json.loads((root/name/'summary.json').read_text())
    original=json.loads((root.parent/'painted-appearance/final.json').read_text())
    assert stats['native']==original['memory']['blue_varied-8000']
    (root/'summary.json').write_text(json.dumps(stats,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--cell',type=int);a=p.parse_args()
    if a.cell is None:summarize(a.root)
    else:run(a.root,a.cell)
