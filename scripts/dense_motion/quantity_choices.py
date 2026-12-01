"""Construct area-balanced, independent-stock choices and score frozen group descriptors."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from dense_motion.original_count_transfer import assess
from dense_motion.shared_ownership_predict import predict

STOCKS = np.repeat(np.arange(2, 6), 2)


def describe(clip, empty, answer):
    # Position-centered RGB appearance and adjacent-frame change, pooled within inferred groups.
    first = clip[0].astype(np.float32)
    planes = np.concatenate([first-empty, clip[1].astype(np.float32)-first], axis=-1)/255
    padded = np.pad(planes, ((8,8),(8,8),(0,0)))
    members = np.asarray(answer['region_groups'])
    centers = np.rint(answer['row_column_centers']).astype(int)
    patches = [padded[y:y+16,x:x+16].reshape(8,2,8,2,6).mean((1,3)).ravel() for y,x in centers]
    features = np.asarray([np.mean(np.asarray(patches)[members==g],axis=0) for g in np.unique(members)], dtype='f')
    assert len(features)==answer['count']
    return features.reshape(-1,384)


def extract(args):
    root, path = args
    torch.set_num_threads(1)
    out = root/'groups'/path.name
    if out.exists():return
    with np.load(path) as data:
        movies,empty,keep = (data[k] for k in ('clips','empty','keep'))
        area = data['areas'][:,1,[0,-1]]
    sizes = np.empty((8,2,2),int)
    exact = np.empty_like(sizes,bool)
    features=[]
    for k in range(8):
        movie = movies[k,1]
        for s in (0,1):
            ans = predict(root.parent/'shared-ownership',movie,empty,keep,s)
            for d,answer in enumerate(ans):
                measured=assess(movie[4*d],empty,keep,answer,STOCKS[k])
                ix=k,s,d
                assert measured[3]
                sizes[ix]=answer['count'];exact[ix]=measured[0]
                features.append(describe(movie[::1 if d==0 else -1],empty,answer))
    tmp=out.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,sizes=sizes,exact=exact,features=np.concatenate(features).astype('f2'),area=area)
    tmp.replace(out)


def choices(area, ids):
    rows=[];potential=np.zeros(4,int);represented=np.zeros(4,int)
    grouped={}
    for i,ident in enumerate(ids):
        grouped.setdefault((ident//10000,(ident%10000)//4),[]).append(i)
    for block,indices in enumerate(grouped.values()):
        for iq in indices:
            for k,n in enumerate(STOCKS):
                for m in (n-1,n+1):
                    if m not in STOCKS:continue
                    potential[n-2]+=1
                    best={}
                    for ia in indices:
                        if ia==iq:continue
                        for ib in indices:
                            if ib in (iq,ia):continue
                            for ka in np.where(STOCKS==n)[0]:
                                for kb in np.where(STOCKS==m)[0]:
                                    q,a,b=area[iq,k,0],area[ia,ka,1],area[ib,kb,1]
                                    da,db=abs(q-a),abs(q-b)
                                    if da==db:continue
                                    key=bool(da<db)
                                    rank=(abs(a-b),da+db,ia,ka,ib,kb)
                                    if key not in best or rank<best[key]:best[key]=rank
                    if len(best)==2:
                        represented[n-2]+=1
                        for favorable,(_,_,ia,ka,ib,kb) in sorted(best.items()):
                            rows.append((block,iq,k,ia,ka,ib,kb,n,m,int(favorable)))
    return np.asarray(rows,int),represented,potential


def summarize(trials, margin):
    # Average over comparisons within queries so each query contributes equally.
    correct=(margin>0).astype(float)+.5*(margin==0)
    result=[]
    for n in range(2,6):
        sub=trials[:,7]==n
        qi=8*trials[sub,1]+trials[sub,2]
        result.append(np.mean([correct[sub][qi==q].mean(0) for q in np.unique(qi)],axis=0))
    return np.asarray(result)


def run(root,training=False):
    paths=sorted((root/'films').glob('*.npz'))
    if not paths:raise ValueError('No source movies')
    (root/'groups').mkdir(exist_ok=True)
    with ProcessPoolExecutor(8) as pool:
        list(pool.map(extract,[(root,p) for p in paths]))
    if training:return
    ids=[int(p.stem) for p in paths];areas=[];counts=[]
    for p in paths:
        with np.load(root/'groups'/p.name) as z:
            areas.append(z['area']);counts.append(z['sizes'])
    area=np.stack(areas);ct=np.stack(counts)
    t,rep,pot=choices(area,ids)
    _,i,k,j,a,l,b,n,m,f=t.T
    margin=abs(ct[i,k,:,0]-ct[l,b,:,1])-abs(ct[i,k,:,0]-ct[j,a,:,1])
    physical=(abs(STOCKS[k]-STOCKS[b])-abs(STOCKS[k]-STOCKS[a]))
    assert (physical>0).all()
    area_margin=abs(area[i,k,0]-area[l,b,1])-abs(area[i,k,0]-area[j,a,1])
    assert np.array_equal(area_margin>0,f.astype(bool))
    tall=summarize(t,margin);ar=summarize(t,area_margin)
    result=dict(layouts=len(ids),blocks=len(set(t[:,0])),trials=len(t),potential=pot.tolist(),represented=rep.tolist(),
        unique_queries=[len(set(zip(i[n==v],k[n==v]))) for v in range(2,6)],physical_accuracy=1.,
        tally=tall.tolist(),area=ar.tolist(),tally_by_area={str(x):summarize(t[f==x],margin[f==x]).tolist() for x in (0,1)},
        qualified=bool((rep>=.75*pot).all() and (tall>=.90).all() and ((ar>=.40)&(ar<=.60)).all()))
    np.savez_compressed(root/'choices.npz',ids=ids,trials=t)
    (root/'feasibility.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--training',action='store_true')
    a=p.parse_args();run(a.root.resolve(),a.training)
