"""Encode the three teaching and development scene families through the same visual interface."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse,json
import numpy as np
import torch
from scipy.ndimage import label
from dense_motion.repaint_folded_predict import observe
from dense_motion.repaint_folded_teaching import render,settings,coatings
from dense_motion.motion_evidence_held import window
from dense_motion.shared_ownership_features import features


def owners(clip,departures):
    gone=(np.abs(clip.astype('i2')-departures).max(-1)>10)
    return np.where(gone.sum(0)==1,1+gone.argmax(0),0)


def clips(home, family, p, *, held_paint=False):
    if family.startswith('folded'):
        bank=int(family[-3:]);ident=int(p.stem)
        c,k=divmod((ident-bank*1000000)//1000,200)
        for g,q,t in np.ndindex(2,2,2):
            film=render(ident,c,k,4,settings(101+c,k,4,held_paint),coatings(ident,c,k,held_paint)[q],sign=t,
                        strength=.48,early_rotation=True,chain_arrangement=('open','folded')[g],fold_clearance=True)
            for w,clip in enumerate(film['movies']):
                removals=(film['departures'][w],film['end_departures'][w])
                witness=[owners(clip[d*4],im) for d,im in enumerate(removals)]
                yield (g,q,t,w),clip,film['empty'],window(film),witness,len(removals[0])
    else:
        with np.load(p) as z:
            movies,empty,keep=(z[k] for k in ('clips','empty','keep'))
            if family.startswith('mixed'):
                refs=z['owners']
                for grow,split in np.ndindex(2,2):
                    yield (grow,split,-1,-1),movies[grow,split],empty,keep,refs[grow,split],2+split
            else:
                for stock,arm in np.ndindex(8,2):
                    movie=movies[stock,arm];n=3+stock//4;refs=[]
                    for t in (0,4):
                        ids,_=label((np.abs(movie[t].astype('i2')-empty).max(-1)>10)&keep,np.ones((3,3)))
                        positive=np.flatnonzero(np.bincount(ids.ravel())[1:]>=3)+1
                        assert len(positive)==n
                        remap=np.zeros(ids.max()+1,int);remap[positive]=np.arange(1,n+1)
                        refs.append(remap[ids])
                    yield (stock,arm,-1,-1),movie,empty,keep,refs,n


def pack(root,family,p):
    torch.set_num_threads(1);home=root.parent
    out=root/'packed'/family/(p.stem+'.npz')
    if out.exists():return
    rows=[];labels=[];keys=[];refs=[];meta=[];n_pairs=n_centers=0
    for key,movie,empty,keep,masks,num in clips(home,family,p):
        for seed in (0,1):
            pos,_,_=observe(home,movie,empty,keep,seed)
            for end in (0,1):
                direction=slice(None,None,(-1 if end else 1))
                centers=pos[direction]
                pair,x=features(movie[direction],empty,keep,centers)
                xy=np.rint(centers[0]).astype(int).reshape(-1,2)
                target=masks[end][tuple(xy.T)];a,b=target[pair].T
                y=np.where((a>0)&(b>0),a==b,-1).astype(np.int8)
                rows.append(x.astype(np.float16));labels.append(y);refs.append(target.astype(np.int16))
                n_pairs+=len(y);n_centers+=len(target)
                keys.append((*key,seed,end));meta.append((n_pairs,n_centers,num))
    tmp=out.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,x=np.concatenate(rows),y=np.concatenate(labels),owners=np.concatenate(refs),key=keys,meta=meta)
    tmp.replace(out)


def run(root):
    if not json.loads((root/'source-quality.json').read_text())['qualified']:raise ValueError('Teaching sources did not qualify')
    home=root.parent
    sources={'mixed_train':root/'mixed','cylinder_train':root/'cylinders','mixed_dev':home/'mixed-whole-bodies',
             'cylinder_dev':home/'original-count-transfer',**{f'folded{b}':home/'repaint-forecast-pixels'/str(b) for b in (612,614)}}
    tasks=[]
    for family,folder in sources.items():
        (root/'packed'/family).mkdir(parents=True,exist_ok=True)
        tasks.extend((family,p) for p in sorted(folder.glob('[0-9]*.npz')))
    with ProcessPoolExecutor(8) as pool:
        jobs=[pool.submit(pack,root,f,p) for f,p in tasks]
        for j in jobs:j.result()
    print({f:len(list((root/'packed'/f).glob('*.npz'))) for f in sources},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);run(p.parse_args().root)
