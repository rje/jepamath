"""Learn whole physical groups from a rigid-motion forecast in a single movie."""
import argparse,itertools,json,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import numpy as np
import torch
from dense_motion.constant_area_fit import PairReader,train

ARMS=[('forecast','x','y'),('late','distance','y'),('shifted','x','shift')]
LOCK='expected-motion-groups-lock.json'


def describe(points,pairs):
    early,late=points[:,:,0],points[:,:,2]
    early=early-early.mean(axis=2,keepdims=True);late=late-late.mean(axis=2,keepdims=True)
    dot=(early*late).sum((2,3))
    cross=(early[...,0]*late[...,1]-early[...,1]*late[...,0]).sum(2)
    theta=np.arctan2(cross,dot)
    vec=points[:,:,:,pairs[:,0]]-points[:,:,:,pairs[:,1]]
    start=vec[:,:,2]
    length=np.linalg.norm(start,axis=-1)
    unit=start/length[...,None];normal=unit[...,::-1]*[-1,1]
    shape=(*length.shape,17)
    x=np.zeros(shape,np.float32);local=np.zeros_like(x)
    x[...,0]=local[...,0]=length
    for j,frame in enumerate((3,4)):
        delta=vec[:,:,frame]-start
        par=(delta*unit).sum(-1);trans=(delta*normal).sum(-1)
        angle=theta[:,:,None]*((j+1)/2)
        offset=1+j*4
        x[...,offset:offset+4]=np.stack((par,trans,par-length*(np.cos(angle)-1),trans-length*np.sin(angle)),-1)
        local[...,offset:offset+2]=x[...,offset:offset+2]
    magnitude=np.maximum(np.linalg.norm(x[...,3:5],axis=-1),np.linalg.norm(x[...,7:9],axis=-1))
    return x,local,magnitude


def collect(root,panel,cell,rank):
    from dense_motion.constant_movie_area import layout,InvalidMovie
    from dense_motion.sideways_contact_transfer import render
    from dense_motion.three_cap_assembly import Reject
    from dense_motion.rotation_before_release import spin_forecast
    ident=panel*1000000+cell*200000+rank*1000
    folder=root/str(panel);folder.mkdir(exist_ok=True)
    path=folder/f'{ident}.npz'
    if path.is_file() or path.with_suffix('.rejected').is_file():return
    try:
        stats,tracks,ref,_=layout(root.parent,panel,cell,rank,observations=True,renderer=partial(render,early_rotation=True),independent_witness=True)
    except (InvalidMovie,Reject) as e:
        path.with_suffix('.rejected').write_text(str(e));return
    pairs=np.asarray(list(itertools.combinations(range(ref.shape[-1]),2)))
    x,local,magnitude=describe(tracks,pairs)
    np.testing.assert_allclose(magnitude,spin_forecast(tracks,pairs)[0],atol=1e-5)
    np.savez_compressed(path,x=x,local=local,magnitude=magnitude,ref=ref,pairs=pairs,swaps=stats['swapped_frames'])


def render_panel(root,panel):
    n=24 if panel in (509,511) else 16
    with ProcessPoolExecutor(10) as pool:
        futures=[pool.submit(collect,root,panel,c,r) for c in range(4) for r in range(n)]
        for f in futures:f.result()


def prepare(root):
    blocks=[];lengths=[];weights=[];panels={}
    for panel in (509,511):
        files=sorted((root/str(panel)).glob('*.npz'));swaps=0
        for f in files:
            with np.load(f) as d:
                x,local,mag,ref,pairs=[d[k] for k in ('x','local','magnitude','ref','pairs')]
                swaps+=int(d['swaps'])
            y=ref[:,pairs[:,0]]==ref[:,pairs[:,1]];shift=y.copy()
            for k in range(len(pairs)):
                rng=np.random.default_rng([int(f.stem),k,544])
                shift[:,k]=np.roll(y[:,k],rng.integers(1,len(y)))
            y=np.tile(y.ravel(),2);size=len(y);lengths.append(size);weights.append(np.full(size,1./size))
            blocks.append((x.reshape(-1,17),local.reshape(-1,17),mag.ravel(),y,np.tile(shift.ravel(),2)))
        panels[panel]=dict(layouts=len(files),swaps=swaps)
    gate=all(v['layouts']==96 and v['swaps']==0 for v in panels.values())
    result=dict(panels=panels,qualifies=gate)
    if gate:
        x,local,mag,y,shift=map(np.concatenate,zip(*blocks))
        assert np.isfinite(x).all() and np.isfinite(mag).all()
        grid=np.arange(241)/20
        weights=np.concatenate(weights)/len(lengths)
        scores=(((mag[:,None]<=grid)==y[:,None])*weights[:,None]).sum(0)
        cutoff=float(grid[np.flatnonzero(scores>=scores.max()-1e-12)[0]])
        result.update(cutoff=cutoff,train_pair_accuracy=float(scores.max()),classes=np.bincount(y.astype(int)).tolist(),shift_agreement=float((y==shift).mean()))
        count=np.array(lengths)
        table=np.zeros((len(lengths),max(lengths)),int)
        start=0
        for i,n in enumerate(lengths):
            table[i,:n]=np.arange(start,start+n);start+=n
        dest=root/'upload';dest.mkdir(exist_ok=True)
        f=dest/'training.npz';np.savez_compressed(f,x=x,distance=local,y=y.astype('f'),shift=shift.astype('f'),table=table,count=count)
        Path(__file__).with_name(LOCK).write_text(json.dumps({f.name:hashlib.sha256(f.read_bytes()).hexdigest()},indent=2)+'\n')
    (root/'quality.json').write_text(json.dumps(result,indent=2)+'\n')


@torch.inference_mode()
def assess(root,panel):
    from dense_motion.two_weak_probes import components
    quality=json.loads((root/'quality.json').read_text())
    heads={}
    for s in (0,1):
        for a,_,_ in ARMS:
            model=PairReader();model.load_state_dict(torch.load(root/'results'/f'{s}-{a}.pt',weights_only=True,map_location='cpu'))
            heads[s,a]=model.eval()
    n=64 if panel==544 else 96
    files=sorted((root/str(panel)).glob('*.npz'));reject=list((root/str(panel)).glob('*.rejected'))
    assert len(files)+len(reject)==n
    scores=np.zeros((n,2,4,3),bool);swaps=0
    for i,f in enumerate(files):
        with np.load(f) as d:
            x,local,mag,ref,pairs=[d[k] for k in ('x','local','magnitude','ref','pairs')]
            swaps+=int(d['swaps'])
        for s in (0,1):
            preds=[heads[s,a](torch.from_numpy(local if a=='late' else x)).numpy()>0 for a,_,_ in ARMS]+[mag<=quality['cutoff']]
            for j,pred in enumerate(preds):
                for t in (0,1):
                    flags=[]
                    for w,truth in enumerate(ref):
                        _,group=components(len(truth),pairs[pred[t,w]])
                        flags.append(np.array_equal(group[:,None]==group,truth[:,None]==truth))
                    scores[i,s,j,t]=all(flags)
                scores[i,s,j,2]=scores[i,s,j,:2].all()
    bootstrap=np.random.default_rng(panel).integers(n,size=(10000,n))
    cmp={}
    for s in (0,1):
        for j in (1,2,3):
            diff=scores[:,s,0,2].astype(int)-scores[:,s,j,2]
            cmp[f'{s}_{j}']=[int(diff.sum()),*np.quantile(diff[bootstrap].sum(1),[.025,.975]).tolist()]
    result=dict(order=[a for a,_,_ in ARMS]+['scalar'],views=['first','other','both_independently'],verified=len(files),swaps=swaps,
                complete=scores.sum(0).tolist(),comparisons=cmp)
    if panel==544:
        result['qualifies']=bool(len(files)>=61 and not swaps and np.all(scores[:,:,0,2].sum(0)>=48) and
                                 all(cmp[f'{s}_{j}'][0]>=6 and cmp[f'{s}_{j}'][1]>0 for s in (0,1) for j in (1,2)))
    np.savez_compressed(root/f'{panel}-layouts.npz',scores=scores)
    (root/f'{panel}.json').write_text(json.dumps(result,indent=2)+'\n')
    return scores


def screen(root):
    banks=[assess(root,panel) for panel in (509,511)]
    both=np.stack([s[...,2].sum(0) for s in banks])
    diff=both[:,:,0:1]-both[:,:,1:3]
    gate=bool(np.all(both[:,:,0]>=48) and np.all(diff>=0) and np.all(diff.mean(0)>=6))
    (root/'training.json').write_text(json.dumps(dict(qualifies=gate,complete=both.tolist(),gains=diff.tolist()),indent=2)+'\n')
    if gate:
        render_panel(root,544);assess(root,544)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('collect','train','assess'));p.add_argument('root',type=Path);p.add_argument('out',nargs='?',type=Path);a=p.parse_args()
    if a.mode=='train':train(a.root,a.out,lock=LOCK,arms=ARMS)
    elif a.mode=='assess':screen(a.root)
    else:
        for panel in (509,511):render_panel(a.root,panel)
        prepare(a.root)
