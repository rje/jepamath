"""Use complementary native RGB views while keeping detected tracks and learned memory fixed."""
from pathlib import Path
from itertools import product
import argparse
import json
import numpy as np
import torch
from dense_motion.two_groups_score import tracks
from dense_motion.covered_assemblies import visible_tracks,candidates,patches,patch_scores,batch_scores,components
from dense_motion.mixed_paint_lesson_score import PAINTS,networks
from dense_motion.covered_memory_score import score,draws,describe

MODES=('initial','first_three','last','five')
ARMS=('start','mixed-8000')


def scores(net,frames,empty,positions,valid,pairs):
    rgb=[];keys=[];n=len(pairs)
    for t in range(5):
        indices=[i for i,(a,b) in enumerate(pairs) if valid[t,a] and valid[t,b]]
        if not indices:continue
        rgb.extend(patches(positions[t],[pairs[i] for i in indices],frames[t],empty))
        keys.extend((t,i) for i in indices)
    table=np.full((5,n),np.nan)
    table[tuple(np.array(keys).T)]=patch_scores(net,np.stack(rgb),'full')
    assert np.isfinite(table[0]).all()
    latest=4-np.argmax(np.isfinite(table[::-1]),axis=0)
    return np.stack([table[0],np.nanmean(table[:3],axis=0),table[latest,np.arange(n)],np.nanmean(table,axis=0)]),np.isfinite(table).sum(0)


@torch.inference_mode()
def run(root,c):
    study=root.parent/'mixed-paint-lesson';folder=study/'memory'/f'cell-{c}'
    ids=json.loads((folder/'manifest.json').read_text())['ids'];nets=[]
    for s in (0,1):
        det,mot,apps=networks(study,s,False)
        apps[ARMS[1]]=networks(study,s,True)[2][ARMS[1]];nets.append((det,mot,apps))
    rows={};coverage=np.zeros((4,2,5),int)
    for ident in ids:
        with np.load(folder/f'{ident}.npz') as raw:
            z={k:raw[k] for k in ('box','hopper','closed','empty')}
            for q,p in enumerate(PAINTS):
                z['movies']=raw[p];films=z['movies'].reshape(8,5,128,128,3);case={}
                for s,(det,mot,apps) in enumerate(nets):
                    track,_,xy=visible_tracks(z,det);native=[];pred={(a,k):[] for a,k in product(ARMS,MODES)}
                    for o,loc in enumerate(track):
                        n,pairs,x=candidates(loc,16);native.append(n)
                        if pairs:positions,mask=tracks(loc);motion=batch_scores(mot,np.array(x))<.5
                        for a in ARMS:
                            if pairs:
                                prob,nvalid=scores(apps[a],films[o],z['empty'],positions,mask,pairs)
                                if a=='start':coverage[q,s]+=np.bincount(nvalid,minlength=6)[1:]
                                decisions=(prob<.5)&motion
                            else:decisions=[[] for _ in MODES]
                            for k,v in zip(MODES,decisions,strict=True):
                                pred[a,k].append(components(n,[pair for pair,on in zip(pairs,v,strict=True) if on])[0])
                    for key,val in pred.items():case.setdefault(key,[]).append((val,xy,native))
                for (a,k),out in case.items():rows.setdefault((p,a,k),[]).append(out)
    for (p,a,k),out in rows.items():
        dest=root/'scores'/f'{p}-{a}-{k}';dest.mkdir(exist_ok=True,parents=True)
        z=dict(ids=ids,counts=[[v[0] for v in r] for r in out],locations=[[v[1] for v in r] for r in out],native=[[v[2] for v in r] for r in out])
        if k=='initial':
            old=np.load(study/'scores/memory'/f'{p}-{a}'/f'cell-{c}.npz')
            for field,value in z.items():np.testing.assert_array_equal(value,old[field])
        np.savez_compressed(dest/f'cell-{c}.npz',**z)
    np.save(root/f'coverage-{c}.npy',coverage)


def summary(root):
    result={};arrays={};effects={};gates={};rd=draws(4,16,462571)
    for p,a,k in product(PAINTS,ARMS,MODES):
        key=f'{p}-{a}-{k}';folder=root/'scores'/key;score(folder,462,root.parent)
        result[key]=json.loads((folder/'summary.json').read_text())
        with np.load(folder/'layouts.npz') as f:
            for s in (0,1):
                x=np.zeros((64,3))
                for q,n in product((0,1),(1,2,3)):
                    pred=f[f'{q}_{s}_{n}_learned'].reshape(32,-1,2)
                    x[q::2,n-1]=(abs(pred-[n+1,n+2])<.5).all(2).mean(1)
                arrays[p,a,k,s]=x.mean(1)
    for a,k,s in product(ARMS,MODES,(0,1)):
        def diff(p):return arrays[p,a,k,s]-arrays[p,a,'initial',s]
        mixed=describe(.5*(diff('mixed')+diff('inverse')),rd)
        familiar=describe(diff('familiar'),rd)
        key=f'{a}_{k}_{s}';effects[key]=dict(mixed=mixed,familiar=familiar)
        gates[key]=bool(mixed[0]>=.05 and mixed[1]>0 and familiar[0]>=-.05)
    coverage=np.stack([np.load(root/f'coverage-{i}.npy') for i in range(4)]).sum(0)
    (root/'final.json').write_text(json.dumps(dict(memory=result,effects=effects,gates=gates,coverage=coverage.tolist()),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--cell',type=int);a=p.parse_args()
    if a.cell is None:summary(a.root)
    else:run(a.root,a.cell)
