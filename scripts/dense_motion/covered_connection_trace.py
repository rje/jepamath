"""Replace either learned pair decision by the filmed outcome in native blue stock visits."""
import argparse
from pathlib import Path
import json
import numpy as np
import torch
from dense_motion.three_cap_assembly import build, scene, render_rows
from dense_motion.painted_appearance_score import networks
from dense_motion.covered_assemblies import visible_tracks,partition,window,candidates,patches,patch_scores,batch_scores,components
from dense_motion.conditional_image_data import BLUE
from dense_motion.covered_memory_score import score

ARMS=('native','motion_corrected','appearance_corrected','both_corrected')


@torch.inference_mode()
def run(root,cell):
    study=root.parent/'painted-appearance'
    folder=study/'memory'/f'cell-{cell}'
    ids=json.loads((folder/'manifest.json').read_text())['ids']
    nets=[networks(study,s,True) for s in (0,1)]
    data={a:[] for a in ARMS};votes=[];sites=[]
    for rank,ident in enumerate(ids):
        with np.load(folder/f'{ident}.npz') as raw:
            z={k:raw[k] for k in ('box','hopper','empty','closed')};z['movies']=raw['blue']
        footage=[]
        for site in (0,1):
            touching=site==(rank//2)%2
            film=build(ident,cell,rank,scale=(.85,1.15)[rank%2],matched=True,touching=touching,
                       common_motion=not touching,outward=True,site=site,paint_override=BLUE,departure_geometry=True)
            lid=(np.array([(.073,-.073)[site],0.]),np.array([.067,.108]))
            layout=scene(ident,cell)
            for w in range(4):
                stages=[film['geometry'][w][0],*film['departure_geometry'][w]]
                im,*removed=render_rows(layout,stages,.009*(.85,1.15)[rank%2],[lid])
                np.testing.assert_array_equal(im,z['movies'][site,w,0])
                gone=abs(im.astype(np.int16)-np.stack(removed)).max(-1)>10
                assert gone.any((1,2)).sum()==(1+w.bit_count())
                footage.append(gone)
        sites.append([site==(rank//2)%2 for site in (0,1)])
        case={a:[] for a in ARMS};audit=[]
        for det,mot,apps in nets:
            tracks,starts,xy=visible_tracks(z,det)
            app=apps['varied-8000'];pred={a:[] for a in ARMS};sizes=[];notes=[]
            delta=abs(starts.astype(np.int16)-z['closed']).max(-1)>10
            for o,logits in enumerate(det(torch.from_numpy(starts)).numpy()):
                native=partition(logits,window(z))[0]
                masks=native[(native&delta[o]).sum((1,2))>=.5*native.sum((1,2))]
                centers=np.array([np.argwhere(m).mean(0) for m in masks]).reshape(-1,2)
                n,pairs,x=candidates(tracks[o],16)
                assert len(masks)==n
                np.testing.assert_allclose(centers,tracks[o][0,:n])
                sizes.append(n)
                flags=(masks[:,None]&footage[o]).sum((-1,-2))>=.5*masks.sum((-1,-2))[:,None]
                known=flags.sum(1)==1
                audit_pairs=np.zeros((2,2,2),int);unknown=0
                if pairs:
                    m=batch_scores(mot,np.array(x))<.5
                    rgb=np.array(patches(centers,pairs,starts[o],z['empty']))
                    a=patch_scores(app,rgb,'full')<.5
                    truth=[]
                    for i,(j,k) in enumerate(pairs):
                        valid=known[j] and known[k]
                        same=bool(valid and flags[j].argmax()==flags[k].argmax());truth.append(same)
                        if valid:audit_pairs[int(same),int(m[i]),int(a[i])]+=1
                        else:unknown+=1
                    truth=np.array(truth)
                    decisions=(m&a,truth&a,m&truth,truth)
                else:decisions=([],[],[],[])
                for arm,choice in zip(ARMS,decisions,strict=True):
                    pred[arm].append(components(n,[pair for pair,yes in zip(pairs,choice,strict=True) if yes])[0])
                notes.append([n,int(known.sum()),len(pairs),unknown,*audit_pairs.ravel()])
            for arm in ARMS:case[arm].append((pred[arm],xy,sizes))
            audit.append(notes)
        votes.append(audit)
        for arm in ARMS:data[arm].append(case[arm])
    for arm,rows in data.items():
        dest=root/arm;dest.mkdir(exist_ok=True,parents=True)
        z=dict(ids=ids,counts=np.array([[v[0] for v in row] for row in rows]),locations=np.array([[v[1] for v in row] for row in rows]),native=np.array([[v[2] for v in row] for row in rows]))
        if arm=='native':
            previous=np.load(study/'scores/memory/blue-varied-8000'/f'cell-{cell}.npz')
            for k,v in z.items():np.testing.assert_array_equal(v,previous[k])
        np.savez_compressed(dest/f'cell-{cell}.npz',**z)
    np.savez_compressed(root/f'votes-{cell}.npz',ids=ids,votes=votes,touching=sites)


def summarize(root):
    out={}
    for arm in ARMS:
        score(root/arm,458,root.parent)
        out[arm]=json.loads((root/arm/'summary.json').read_text())
    original=json.loads((root.parent/'painted-appearance/final.json').read_text())
    assert out['native']==original['memory']['blue_varied-8000']
    (root/'trace.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--cell',type=int);a=p.parse_args()
    if a.cell is None:summarize(a.root)
    else:run(a.root,a.cell)
