"""Compare distance ranges from region centroids and image-surface motion."""
import argparse,gzip,json,pickle
from pathlib import Path
import cv2
import numpy as np
import torch
from dense_motion.motion_evidence_held import film as held_film, load, model, settings, coatings, components, window, changed_masks, locations
from dense_motion.motion_veto_pilot import film as pilot_film
from dense_motion.motion_range_trace import spread
from dense_motion.connector_coat_data import label_graph
from dense_motion.four_cap_transfer import pairs_from_masks


def surface(frames,masks,pairs):
    n=len(masks)
    if not n or not len(pairs):return np.zeros(len(pairs)),np.zeros(len(pairs),bool)
    gray=[cv2.cvtColor(np.ascontiguousarray(f),cv2.COLOR_RGB2GRAY) for f in frames]
    positions=np.full((5,n,2),np.nan,np.float32)
    positions[0]=[np.argwhere(m).mean(0)[::-1] for m in masks]
    opts=dict(winSize=(7,7),maxLevel=1,criteria=(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,20,.01))
    for t in range(1,5):
        valid=np.isfinite(positions[t-1]).all(1)
        if not valid.any():break
        start=positions[t-1,valid].reshape(-1,1,2)
        end,a,_=cv2.calcOpticalFlowPyrLK(gray[t-1],gray[t],start,None,**opts)
        back,b,_=cv2.calcOpticalFlowPyrLK(gray[t],gray[t-1],end,None,**opts)
        ok=a.ravel().astype(bool)&b.ravel().astype(bool)&(np.linalg.norm(back-start,axis=2).ravel()<=1)
        positions[t,np.flatnonzero(valid)[ok]]=end[ok,0]
    p=np.asarray(pairs,int)
    dist=np.linalg.norm(positions[:,p[:,0]]-positions[:,p[:,1]],axis=-1)
    valid=np.isfinite(dist);ok=valid.sum(0)>=3;value=np.zeros(len(p))
    value[ok]=(np.where(valid,dist,-np.inf).max(0)-np.where(valid,dist,np.inf).min(0))[ok]
    return value,ok


@torch.inference_mode()
def cache(root,c,panel,reference=None):
    cv2.setNumThreads(1)
    home=root.parent
    cuts=json.loads((home/'center-readout-481/thresholds.json').read_text())
    marks=[load(model(),home/'repaint-centers/results'/f'{s}-varied-2000.pt') for s in (0,1)]
    if panel==495:
        ids=np.load(home/'motion-veto-pilot'/f'{c}.npz')['layouts'][:,0]
    else:
        ids=sorted(int(p.name.split('.')[0]) for p in (home/'motion-evidence-497').glob('497*.pkl.gz') if (int(p.name.split('.')[0])-497000000)//200000==c)
        assert len(ids)==16
    data=[]
    for ident in ids:
        rank=(ident-panel*1000000-c*200000)//1000;n=3+(rank//4+c)%2
        paint=settings(c+101,rank,n,panel==497);coats=coatings(ident,c,rank,panel==497)
        known={}
        if panel==497:
            with gzip.open(home/'motion-evidence-497'/f'{ident}.pkl.gz','rb') as f:
                known={tuple(a[:5]):a for a in pickle.load(f)}
        conditions=[(1, (rank+c)%2),(2, (rank+c)%2)] if panel==495 else list(np.ndindex(2,2))
        for r,q in conditions:
            z=(pilot_film(ident,c,rank,n,paint,coats[q],r==1) if panel==495 else held_film(ident,c,rank,n,paint,coats[q],regime=r))
            twin=None
            if reference and panel==497 and r==1:
                twin=held_film(ident,c,rank,n,paint,coats[q],regime=2)['track_masks']
            flat=z['movies'].reshape(-1,128,128,3);keep=window(z)
            rev=dict(z,movies=z['movies'][:,::-1].copy(),cap_masks=z['track_masks'][:,-1],departures=z['end_departures'])
            for s,net in enumerate(marks):
                h=net(torch.from_numpy(flat))[:,0].sigmoid().numpy();cut=cuts[str(s)]['centroid']['threshold']
                ms=[changed_masks(f,z['empty'],keep,locations(hh,keep,'centroid',cut)) for f,hh in zip(flat,h)]
                order=np.arange(len(ms)).reshape(-1,5)[:,::-1].ravel()
                for d,(view,seq) in enumerate(((z,ms),(rev,[ms[j] for j in order]))):
                    for w,(k,pairs,x,_,y,_,m) in enumerate(pairs_from_masks(view,seq,return_masks=True)):
                        x=np.asarray(x,np.float32).reshape(-1,9,4,3)
                        native=spread(x)
                        if reference:
                            order=slice(None,None,-1 if d else 1)
                            features=reference(z['track_masks'][w,order],m,pairs,twin[w,order] if twin is not None else None)
                        else:features=surface(view['movies'][w],m,pairs)
                        if panel==497:
                            rec=known[(r,q,s,d,w)]
                            np.testing.assert_array_equal(rec[7],x)
                            np.testing.assert_array_equal(rec[9],y)
                        data.append((ident,r,q,s,d,w,y,*native,*features))
        print(panel,c,rank,flush=True)
    with gzip.open(root/f'{panel}-{c}.pkl.gz','wb',compresslevel=1) as f:pickle.dump(data,f,protocol=5)


def read(root,panel):
    allrows=[]
    for c in range(4):
        with gzip.open(root/f'{panel}-{c}.pkl.gz','rb') as f:allrows.extend(pickle.load(f))
    return allrows


def calibrate(root):
    rr=read(root,495);out={}
    for s,method in np.ndindex(2,2):
        vals=[];total=0
        for _,r,q,seed,d,w,y,*obs in rr:
            if seed!=s:continue
            dist,valid=obs[2*method:2*method+2]
            negative=np.ones(len(y),bool) if r==2 else y==0
            total+=negative.sum();vals.extend(dist[valid&negative])
        out[f'{s}_{method}']=dict(threshold=float(np.quantile(vals,.95,method='higher')),total=int(total),measurable=len(vals))
    (root/'thresholds.json').write_text(json.dumps(out,indent=2)+'\n')


def assess(root):
    threshold=json.loads((root/'thresholds.json').read_text());rr=read(root,497)
    lookup={tuple(a[:6]):a[7:] for a in rr};joint={};avail={}
    for file in sorted((root.parent/'motion-evidence-497').glob('497*.pkl.gz')):
        ident=int(file.name.split('.')[0])
        with gzip.open(file,'rb') as f: records=pickle.load(f)
        per={}
        for r,q,s,d,w,k,pair,x,app,y,anchor,ov,area,tr in records:
            if r==2:continue
            obs=lookup[ident,r,q,s,d,w]
            joins=[app<.5,y==0]
            for j in (0,1):
                dist,good=obs[2*j:2*j+2]
                avail.setdefault(f'{s}_{r}_{q}_{j}',[]).extend(good)
                joins.append((app<.5)&~(good&(dist>threshold[f'{s}_{j}']['threshold'])))
            for name,join in zip(('appearance','removal','centroid','surface'),joins):
                count=components(k,pair[join])[0]
                per.setdefault(f'{s}_{r}_{q}_{name}',[]).append((tr>=0).all() and count==len(set(tr)) and label_graph(k,pair,join,anchor,ov,area,tr))
        for key,v in per.items():joint.setdefault(key,[]).append(all(v))
    result={k:int(sum(v)) for k,v in joint.items()};av={k:float(np.mean(v)) for k,v in avail.items()}
    old=json.loads((root.parent/'motion-evidence-497/final.json').read_text())['systems']
    for s,r,q in np.ndindex(2,2,2):
        for arm in ('appearance','removal'):assert result[f'{s}_{r}_{q}_{arm}']==round(64*old[f'{s}_{r}_{q}_{arm}']['joint'][0])
    gates={}
    for s in (0,1):
        gates[s]=bool(result[f'{s}_1_1_surface']-result[f'{s}_1_1_centroid']>=.10*64 and
                      result[f'{s}_1_0_surface']-result[f'{s}_1_0_centroid']>=-.05*64 and
                      result[f'{s}_0_1_surface']-result[f'{s}_0_1_appearance']>=-.05*64 and
                      all(av[f'{s}_{r}_{q}_1']>=.90 for r,q in np.ndindex(2,2)))
    (root/'final.json').write_text(json.dumps(dict(layouts=result,available=av,gates=gates),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--panel',type=int,choices=(495,497));p.add_argument('--cell',type=int)
    a=p.parse_args()
    if a.cell is None:
        if a.panel==495:calibrate(a.root)
        else:assess(a.root)
    else:cache(a.root,a.cell,a.panel)
