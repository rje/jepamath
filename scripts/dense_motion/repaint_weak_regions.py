"""Witness weak pair relations on the learned repaint detector's own regions."""
import argparse,gzip,hashlib,json,pickle
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from dense_motion.group_consistency import correct
from dense_motion.initial_scale_confirmation import multiscale
from dense_motion.localizing_a_split import metrics,predictions,METRICS
from dense_motion.localized_probes import read
from dense_motion.motion_evidence_held import changed_masks,locations,window
from dense_motion.native_forecast_errors import category
from dense_motion.native_forecast_groups import banks,rows_for,pair_features
from dense_motion.native_marker_recovery import geometry,readers
from dense_motion.native_motion_forecast import setup
from dense_motion.one_object_difference import refinements
from dense_motion.passive_proposal_ceiling import outcome
from dense_motion.repaint_student_score import students
from dense_motion.sideways_contact_transfer import coatings,render,settings


def film_labels(image,removals,masks,pairs):
    changes=(np.abs(image.astype(np.int16)-removals).max(-1)>10)
    present=(masks[:,None]&changes).sum((-2,-1))>=.5*masks.sum((-2,-1))[:,None]
    finite=present.sum(1)==1
    owner=present.argmax(1)
    a,b=pairs.T
    return np.where(finite[a]&finite[b],(owner[a]!=owner[b]).astype(float),np.nan)


@torch.inference_mode()
def collect(root,panel,c,k,*,strong=False):
    home=root.parent;ident=panel*1000000+c*200000+k*1000
    folder=root/str(panel);folder.mkdir(exist_ok=True)
    dest=folder/f'{ident}.pkl.gz'
    if dest.exists() or dest.with_suffix('.rejected').exists():return
    source=home/f'native-strong-rotation-{panel}' if strong else banks(root,panel)
    raw=source/f'{ident}.pkl.gz'
    if not raw.exists():
        assert raw.with_name(f'{ident}.rejected').exists()
        dest.with_suffix('.rejected').write_text('Original film rejected');return
    ref=rows_for(raw)
    if ref is None:
        dest.with_suffix('.rejected').write_text('Unverified filmed physical owners');return
    blob=read(raw);choices=blob['scale_choices']
    n=3+(k//4+c)%2;reserved=panel not in (509,511)
    paints=settings(101+c,k,n,reserved)
    original,_=setup(home);fitted=students(home/'native-repaint-student');rows={}
    for q,coat in enumerate(coatings(ident,c,k,reserved)):
        for t in (0,1):
            film=render(ident,c,k,n,paints,coat,sign=t,strength=.96 if strong else .48,early_rotation=True)
            keep=window(film);frames=film['movies'].reshape(-1,128,128,3)
            assert hashlib.sha256(frames[0].tobytes()).hexdigest()==blob['starts'][q]
            tensor=torch.from_numpy(frames)
            for s,(incumbent,cut,_) in enumerate(original):
                for old,net in ((True,incumbent),(False,fitted[s][0])):
                    heat=multiscale(net,tensor) if choices[s,q][0] else net(tensor)[:,0].sigmoid().numpy()
                    for w,clip in enumerate(film['movies']):
                        ms=[changed_masks(im,film['empty'],keep,locations(h,keep,'centroid',cut))
                            for im,h in zip(clip,heat[5*w:5*w+5])]
                        pos=[np.array([np.argwhere(mask).mean(0) for mask in group]).reshape(-1,2) for group in ms]
                        for d in (0,1):
                            key=(s,q,t,d,w);f=4*d
                            row=geometry(ms[f],pos[f],film['track_masks'][w,f],ref[key]['tr'])
                            removals=film['end_departures' if d else 'departures'][w]
                            row['y']=film_labels(clip[f],removals,ms[f],row['pair'])
                            if old:
                                np.testing.assert_array_equal(row['pair'],ref[key]['pair'])
                                np.testing.assert_array_equal(row['y'],ref[key]['y'])
                            else:
                                row['single_forecast']=pair_features(pos,d,row['pair'])
                                rows[key]=row
    temp=dest.with_suffix('.tmp')
    with gzip.open(temp,'wb',compresslevel=2) as f:pickle.dump(dict(rows=rows),f,protocol=5)
    temp.replace(dest)


@torch.inference_mode()
def assess(root,panel):
    heads,_=readers(root.parent)
    n=96 if panel in (509,511) else 64
    flags=np.zeros((n,2,2,3),bool);splits=np.zeros((n,2,2,len(METRICS)))
    counts=np.zeros((2,3),int);reasons=defaultdict(Counter);verified=0
    for i in range(n):
        c,k=divmod(i,n//4);ident=panel*1000000+c*200000+k*1000
        path=root/str(panel)/f'{ident}.pkl.gz'
        if not path.exists():
            assert path.with_suffix('.rejected').exists();continue
        rows=rows_for(path);assert rows is not None
        flags[i]=True;verified+=1
        worlds=sorted({v[-1] for v in rows})
        truth=np.array([rows[0,0,0,0,w]['tr'] for w in worlds])
        number=np.array([len(set(y)) for y in truth]);same=(truth[:,:,None]==truth[:,None,:]).astype(np.int8)
        ii,jj=np.array(refinements(truth)).T
        failures=defaultdict(set)
        for s,q,t,d in np.ndindex(2,2,2,2):
            obs=[]
            for w in worlds:
                row=rows[s,q,t,d,w];np.testing.assert_array_equal(row['tr'],truth[w])
                x,_=row['single_forecast'];edge=heads[s](torch.from_numpy(x)).numpy()>0
                pred=predictions(row,edge);obs.append(pred)
                y=row['y'];counts[s]+=[int((y==0).sum()),int((y==1).sum()),len(y)]
                corrected=np.where(np.isfinite(y),y==0,edge)
                reason='correct' if pred[3] else outcome(row)
                possible=reason in ('possible','correct')
                if reason=='possible':reason='stable' if len(x) and x[0,-1] else 'missing'
                failures[s,q].add(reason)
                flags[i,s,q]&=[pred[3],possible,correct(row,corrected)]
            splits[i,s,q]+=metrics(obs,number,same,ii,jj)/4
        for (s,q),v in failures.items():reasons[f'{s}_{q}'][category(v)]+=1
    with np.load(root.parent/'native-repaint-student'/f'{panel}-layouts.npz') as baseline:
        np.testing.assert_array_equal(flags[...,:2],baseline['flags'][:,0,:,:,1,:])
    assert not (flags[...,2]&~flags[...,1]).any()
    idx=np.random.default_rng(panel).integers(n,size=(10000,n))
    total=flags.sum(0);gap=total[:,1,1]-total[:,1,0]
    teaching=(verified>=90 and (counts[:,:2]>=1000).all() and
              ((counts[:,0]+counts[:,1])/counts[:,2].clip(1)>=.95).all() and
              ((total[:,1,1]-total[:,1,2])<=4).all())
    useful=bool((gap>=12).all() and all(reasons[f'{s}_1']['stable_tracks_only']>reasons[f'{s}_1']['missing_tracks_only'] for s in (0,1)))
    out=dict(verified=verified,counts=counts.tolist(),count_columns=['filmed_joins','filmed_splits','attempts'],
             totals=total.tolist(),metrics=['complete','attainable','filmed_edges_plus_reader'],
             weak_errors=reasons,weak_relearn_opportunity=useful,qualifies_teaching=bool(teaching) if n==96 else None,
             change_metrics=METRICS,changes=splits.mean(0).tolist(),
             change_lower=np.quantile(splits[idx].mean(1),.025,axis=0).tolist(),
             change_upper=np.quantile(splits[idx].mean(1),.975,axis=0).tolist())
    (root/f'{panel}.json').write_text(json.dumps(out,indent=2)+'\n')
    np.savez_compressed(root/f'{panel}-layouts.npz',flags=flags,changes=splits)


def render_bank(root,panel,*,strong=False):
    ranks=24 if panel in (509,511) else 16
    with ProcessPoolExecutor(10) as pool:
        jobs=[pool.submit(collect,root,panel,c,k,strong=strong) for c in range(4) for k in range(ranks)]
        for job in jobs:job.result()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('collect','assess'));p.add_argument('root',type=Path)
    p.add_argument('panel',type=int,choices=(509,511,572,576));a=p.parse_args()
    if a.mode=='collect':render_bank(a.root,a.panel)
    else:assess(a.root,a.panel)
