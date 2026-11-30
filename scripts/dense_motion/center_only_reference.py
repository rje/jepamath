"""Replace region coordinates with filmed cap centers without correcting their tracked identities."""
import argparse,gzip,json,pickle
from pathlib import Path
import numpy as np
import torch
from dense_motion.two_weak_probes import film,settings,coatings,networks,load_movies,pair_up,score
from dense_motion.rigid_track_tails import frame_info
from dense_motion.motion_evidence_held import window,locations,changed_masks,pairs_from_masks


def recenter(pair,x,seq,caps,d):
    frames=[frame_info(ms,cs) for ms,cs in zip(seq,caps)]
    mid=frames[0][0][pair].mean(1)
    native=32*x[:,:5,:2,:2]+mid[:,None,None];corrected=native.copy()
    tracked=x[:,:5,:2,2]>0;vis=tracked.all(2);hits=0
    for t,(points,cap_id) in enumerate(frames):
        if not len(points):continue
        centroid=np.array([np.argwhere(m).mean(0) for m in caps[t]])
        same=(abs(native[:,t,:,None]-points)<.0001).all(-1);idx=same.argmax(2)
        owner=cap_id[idx];use=(same.sum(2)==1)&(owner>=0)&tracked[:,t]
        corrected[:,t][use]=centroid[owner[use]]
        hits+=use.sum()
    order=slice(None,None,-1 if d else 1)
    delta=corrected[:,order,0]-corrected[:,order,1]
    return dict(pair=pair,pos=native[:,4 if d else 0],ok=vis[:,order],dist=np.linalg.norm(delta,axis=2)),[int(hits),int(tracked.sum())]


@torch.inference_mode()
def collect(root,c,fold):
    home=root.parent;nets=networks(home)
    for p in sorted((home/'two-weak-probes-501').glob('501*.pkl.gz')):
        ident=int(p.name.split('.')[0]);rank=(ident-501000000-c*200000)//1000
        if (ident-501000000)//200000!=c or rank%2!=fold:continue
        with gzip.open(p,'rb') as f:previous=pickle.load(f)
        n=3+(rank//4+c)%2;paint=settings(c+101,rank,n,False);coats=coatings(ident,c,rank,False);out={}
        for q,j in np.ndindex(2,2):
            by={}
            for t in (0,1):
                z=film(ident,c,rank,n,paint,coats[q],moving=j,sign=t)
                flat=z['movies'].reshape(-1,128,128,3);keep=window(z)
                for s,(mark,cut,_) in enumerate(nets):
                    heat=mark(torch.from_numpy(flat))[:,0].sigmoid().numpy()
                    masks=[changed_masks(im,z['empty'],keep,locations(h,keep,'centroid',cut)) for im,h in zip(flat,heat)]
                    for d in (0,1):
                        order=-1 if d else 1
                        seq=[masks[i] for i in np.arange(len(masks)).reshape(-1,5)[:,::order].ravel()]
                        view=z if d==0 else dict(z,movies=z['movies'][:,::-1].copy(),departures=z['end_departures'],cap_masks=z['track_masks'][:,-1])
                        for w,(_,pairs,x,_,_,_,_) in enumerate(pairs_from_masks(view,seq,return_masks=True)):
                            pair=np.asarray(pairs,int).reshape(-1,2);x=np.asarray(x,np.float32).reshape(-1,9,4,3)
                            np.testing.assert_array_equal(pair,previous[s,q,j,t,d,w]['pair'])
                            by[s,t,d,w]=recenter(pair,x,seq[5*w:5*w+5],z['track_masks'][w,::order],d)
            for (s,t,d,w),(a,support) in by.items():
                single,ok,paired,match=pair_up(a,by[s,1-t,0,w][0]);k=(s,q,j,t,d,w)
                np.testing.assert_array_equal(ok,previous[k]['valid'])
                np.testing.assert_array_equal(match,previous[k]['match'])
                out[k]=dict(single=single,paired=paired,support=support)
        with gzip.open(root/p.name,'wb',compresslevel=1) as f:pickle.dump(out,f,protocol=5)
        print(c,rank,flush=True)


def assess(root):
    home=root.parent;movies=load_movies(home/'two-weak-probes-501',501);amend=dict(load_movies(root,501))
    audit=dict(load_movies(home/'rigid-track-tails',501));assert len(movies)==len(amend)==len(audit)==32
    support={}
    for ident,records in movies:
        for k,r in records.items():
            a=amend[ident][k];r['single']=a['single'];r['paired']=a['paired']
            support.setdefault(f'{k[0]}_{k[1]}',np.zeros(2,int))[:]+=a['support']
    folds=[]
    for c in range(4):
        values={(s,m):[] for s in (0,1) for m in ('single','paired')}
        for i,records in movies:
            if (i-501000000)//200000==c:continue
            for k,r in records.items():
                s,q,j,*_=k;v=audit[i][k]
                neg=(r['known']&~r['target']&(r['y']==0)) if j else np.ones(len(r['y']),bool)
                for m,mask,stable in [('single','valid','stable'),('paired','match','both_stable')]:
                    values[s,m].extend(r[m][neg&r[mask]&v[stable]])
        folds.append({str(s):[float(np.quantile(values[s,m],.95,method='higher')) for m in ('single','paired')] for s in (0,1)})
    dest=root/'behavior';dest.mkdir(exist_ok=True);score(dest,501,movies,folds)
    current=json.loads((dest/'final.json').read_text());base=json.loads((home/'rigid-track-tails/stable_negative/final.json').read_text())
    gates={}
    for s in (0,1):
        gains=[]
        for q in (0,1):
            k=f'{s}_{q}_two';gains.append(current['systems'][k]['joint'][0]-base['systems'][k]['joint'][0])
        gates[s]=bool(gains[0]>=-.05 and gains[1]>=.10)
    (root/'final.json').write_text(json.dumps(dict(gates=gates,support={k:v.tolist() for k,v in support.items()},thresholds=folds),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--cell',type=int);p.add_argument('--fold',type=int);a=p.parse_args()
    if a.cell is None:assess(a.root)
    else:collect(a.root,a.cell,a.fold)
