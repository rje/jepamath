"""Preserve the movie pixels around a pair in an observed rigid-motion reference frame."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
import torch

from dense_motion.appearance_lesson_data import LONG,TRANS
from dense_motion.motion_evidence_held import window
from dense_motion.native_marker_recovery import nearby_pairs,readers
from dense_motion.repaint_folded_predict import observe
from dense_motion.repaint_folded_transfer import load_rows
from dense_motion.sideways_contact_transfer import render,settings,coatings


def encoded(clip,empty,centers,pairs):
    raw=np.zeros((len(pairs),5,3,*LONG.shape),np.int16)
    available=np.zeros(len(pairs),bool)
    if len(centers[0])<2 or not len(pairs) or any(len(v)!=len(centers[0]) for v in centers):
        return raw,available
    order=np.arange(len(centers[0]));tracked=[centers[0]]
    for left,right in zip(centers[:-1],centers[1:]):
        _,order=linear_sum_assignment(cdist(left[order],right,'sqeuclidean'))
        tracked.append(right[order])
    a=tracked[0]-tracked[0].mean(0);b=tracked[2]-tracked[2].mean(0)
    angle=np.arctan2((a[:,0]*b[:,1]-a[:,1]*b[:,0]).sum(),(a*b).sum())/2
    base=tracked[2][pairs[:,1]]-tracked[2][pairs[:,0]]
    available[:]=np.linalg.norm(base,axis=-1)>1e-6
    diff=clip.astype(np.int16)-empty.astype(np.int16)
    for t,frame in enumerate(tracked):
        mid=frame[pairs].mean(1)
        ang=(t-2)*angle
        rot=np.array([[np.cos(ang),-np.sin(ang)],[np.sin(ang),np.cos(ang)]])
        vector=base@rot.T
        transverse=vector[:,::-1]*[-1,1]
        coords=mid[:,None,None,:]+LONG[None,:,:,None]*vector[:,None,None,:]+TRANS[None,:,:,None]*transverse[:,None,None,:]
        for ch in range(3):
            obs=map_coordinates(diff[t,:,:,ch].astype('f'),coords.reshape(-1,2).T,order=1,mode='nearest')
            raw[:,t,ch]=np.rint(obs.reshape(len(pairs),*LONG.shape)).astype(np.int16)
    return raw,available


def readings(raw):
    change=np.abs(raw-raw[:,2:3])
    edges=(np.abs(LONG[0])>=.32)
    diff=change[:,:,:,:,edges].mean((2,3,4))
    early=diff[:,:2].mean(1)
    return diff[:,3:].mean(1)-early,early


@torch.inference_mode()
def collect(root,p,path):
    torch.set_num_threads(1);home=root.parent
    ident=int(path.name.split('.')[0]);dst=root/str(p)/f'{ident}.npz'
    if dst.exists():return
    c,k=divmod((ident-p*1000000)//1000,200)
    rows=load_rows(path);movement,_=readers(home)
    parts=[];trace=[]
    for g,q,t in np.ndindex(2,2,2):
        f=render(ident,c,k,4,settings(101+c,k,4,False),coatings(ident,c,k,False)[q],sign=t,
             strength=.48,early_rotation=True,chain_arrangement=('open','folded')[g],fold_clearance=True)
        assert (f['movies'][:,:3]==f['movies'][0,:3]).all()
        for s in (0,1):
            states=[];series=[]
            for w,clip in enumerate(f['movies']):
                row=rows[g,0,q,t,s,0,w]
                centers,_,_=observe(home,clip,f['empty'],window(f),s)
                pair=nearby_pairs(centers[0])
                np.testing.assert_array_equal(row['pair'],pair)
                raw,valid=encoded(clip,f['empty'],centers,pair)
                late,early=readings(raw)
                logits=movement[s](torch.from_numpy(row['x'])).numpy()
                np.testing.assert_array_equal(logits>0,row['frozen_join'])
                active=row['active_y']
                meta=np.column_stack((np.tile([g,s,q,t,w],(len(pair),1)),pair)).astype(np.int16)
                parts.append((meta,raw,valid,active,logits))
                states.append(np.diff(row['tr'])!=0)
                series.append((late,early,valid,logits,active))
            for a in range(8):
                for b in range(a+1,8):
                    if np.sum(states[a]!=states[b])!=1:continue
                    ya,yb=series[a][-1],series[b][-1]
                    for j in np.flatnonzero(np.isfinite(ya)&np.isfinite(yb)&(ya!=yb)):
                        split,join=(a,b) if ya[j]==0 else (b,a)
                        u,v=series[split],series[join]
                        def cmp(left,right):
                            return float(left>right)+.5*float(left==right)
                        tracked=bool(u[2][j] and v[2][j])
                        if tracked:
                            assert u[1][j]==v[1][j]
                        wrong1,wrong2=series[(split+1)%8],series[(join+1)%8]
                        wrongvalid=bool(wrong1[2][j] and wrong2[2][j])
                        error=bool(u[3][j]>0 or v[3][j]<=0)
                        trace.append([g,s,q,t,tracked,error,
                             cmp(u[0][j],v[0][j]) if tracked else .5,
                             cmp(u[1][j],v[1][j]) if tracked else .5,
                             cmp(wrong1[0][j],wrong2[0][j]) if wrongvalid else .5,
                             cmp(-u[3][j],-v[3][j])])
    cols=[np.concatenate(v) for v in zip(*parts,strict=True)]
    tmp=dst.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,keys=cols[0],raw=cols[1],visible=cols[2],active=cols[3],motion=cols[4],
                        trace=np.asarray(trace,dtype='f').reshape(-1,10))
    tmp.replace(dst)


def panel(root,p):
    paths=sorted((root/str(p)).glob('*.npz'))
    layout=[]
    for path in paths:
        with np.load(path) as z:layout.append(z['trace'])
    n=len(paths);passes=True;cells={}
    for g,s,q in np.ndindex(2,2,2):
        table=[];hard=[];coverage=[]
        for data in layout:
            selected=data[(data[:,:3]==[g,s,q]).all(1)]
            coverage.append([int(selected[:,4].sum()),len(selected)])
            table.append(selected[:,6:].mean(0) if len(selected) else np.full(4,.5))
            errors=selected[selected[:,5]==1]
            if len(errors):hard.append(errors[:,6:].mean(0))
        cov=np.sum(coverage,axis=0)
        vals=np.array(table);hard=np.array(hard).reshape(-1,4)
        rng=np.random.default_rng([p,g,s,q])
        boot=rng.integers(n,size=(5000,n))
        effects=vals[:,0,None]-vals[:,[1,2]]
        ci=np.quantile(effects[boot].mean(1),[.025,.975],axis=0)
        hci=None
        if len(hard):
            hci=np.quantile(hard[rng.integers(len(hard),size=(5000,len(hard))),0].mean(1),[.025,.975])
        ok=bool(cov[0]>=.85*max(cov[1],1) and vals[:,0].mean()>=.75 and (effects.mean(0)>=.10).all()
            and (ci[0]>0).all() and len(hard)>=12 and hard[:,0].mean()>=.60 and hci[0]>.5)
        if (g,q)==(1,1):passes &= ok
        cells[f'{g}-{s}-{q}']=dict(layouts=n,counts=cov.tolist(),with_contrasts=sum(v[1]>0 for v in coverage),
            accuracy=vals.mean(0).tolist(),effects=effects.mean(0).tolist(),effect_interval=ci.tolist(),
            hard_layouts=len(hard),hard_accuracy=hard.mean(0).tolist() if len(hard) else None,
            hard_interval=hci.tolist() if hci is not None else None,passes=ok)
    return passes,cells


def run(root):
    home=root.parent;banks={};passed=True
    for p in (612,614):
        (root/str(p)).mkdir(parents=True,exist_ok=True)
        paths=sorted((home/'repaint-folded-teaching'/str(p)).glob('*.pkl.gz'))
        with ProcessPoolExecutor(10) as pool:
            jobs=[pool.submit(collect,root,p,path) for path in paths]
            for j in jobs:j.result()
        ok,cells=panel(root,p)
        passed &= ok;banks[p]=cells
    (root/'result.json').write_text(json.dumps(dict(qualified=passed,banks=banks,
        arms=['late_rgb_change','early_only','wrong_world','frozen_movement_logit']),indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    run(parser.parse_args().root)
