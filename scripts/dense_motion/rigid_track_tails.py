"""Trace unexpectedly large ordinary pair distances back to framewise cap identity."""
import argparse,gzip,json,pickle
from pathlib import Path
import numpy as np
import torch
from dense_motion.two_weak_probes import film,settings,coatings,networks,load_movies,ranges,score as score_probes
from dense_motion.motion_evidence_held import locations,changed_masks,window,pairs_from_masks
from dense_motion.crowded_binding_data import candidates


def frame_info(ms,caps):
    ov=(ms[:,None]&caps).sum((2,3))
    matched=(ov*2>=caps.sum((1,2)))&(ov*2>=ms.sum((1,2))[:,None])
    matched &= (matched.sum(0)==1)[None,:]&(matched.sum(1)==1)[:,None]
    return np.array([np.argwhere(m).mean(0) for m in ms]).reshape(-1,2),np.where(matched.any(1),matched.argmax(1),-1)


def pair_info(pair,x,frames,caps):
    positions,owners=zip(*(frame_info(ms,cap) for ms,cap in zip(frames,caps)))
    mid=positions[0][pair].mean(1);abspos=mid[:,None,None]+32*x[:,:5,:2,:2]
    visible=x[:,:5,:2,2]>0;measured=visible.all(2)
    assignments=np.full(visible.shape,-1,int)
    for t,(pts,own) in enumerate(zip(positions,owners)):
        if not len(pts):continue
        same=(abs(abspos[:,t,:,None,:]-pts)<.0001).all(-1)
        unique=same.sum(-1)==1
        chosen=np.where(unique,own[same.argmax(-1)],-1)
        assignments[:,t]=np.where(visible[:,t],chosen,-1)
    ref=assignments[:,0];initial=(ref>=0).all(1)&(ref[:,0]!=ref[:,1])
    issue=(assignments>=0)&(assignments!=ref[:,None])
    wrong=initial & (issue&measured[:,:,None]).any((1,2))
    stable=initial & (((assignments==ref[:,None]).all(2))|~measured).all(1)
    physical=np.array([[np.argwhere(m).mean(0) for m in f] for f in caps])
    a,b=ref.T;dist=np.linalg.norm(physical[:,a]-physical[:,b],axis=2).T
    foot,_=ranges(dist,measured);native,ok=ranges(np.linalg.norm(abspos[:,:,0]-abspos[:,:,1],axis=-1),measured)
    return dict(initial=initial,stable=stable,switched=wrong,foot=foot,native=native,ok=ok,common_positions=abspos,measured=measured)


@torch.inference_mode()
def collect(root,c,fold):
    home=root.parent;nets=networks(home);bank=home/'two-weak-probes-501'
    for file in sorted(bank.glob('501*.pkl.gz')):
        ident=int(file.name.split('.')[0])
        if (ident-501000000)//200000!=c:continue
        rank=(ident-501000000-c*200000)//1000
        if rank%2!=fold:continue
        with gzip.open(file,'rb') as f:previous=pickle.load(f)
        n=3+(rank//4+c)%2;paint=settings(c+101,rank,n,False);coats=coatings(ident,c,rank,False)
        banked={}
        for q,j in np.ndindex(2,2):
            by={}
            for t in (0,1):
                z=film(ident,c,rank,n,paint,coats[q],moving=j,sign=t)
                keep=window(z);flat=z['movies'].reshape(-1,128,128,3)
                for s,(mark,cut,_) in enumerate(nets):
                    heat=mark(torch.from_numpy(flat))[:,0].sigmoid().numpy()
                    masks=[changed_masks(im,z['empty'],keep,locations(h,keep,'centroid',cut)) for im,h in zip(flat,heat)]
                    for d in (0,1):
                        order=np.arange(len(masks)).reshape(-1,5)[:,::1 if d==0 else -1].ravel()
                        seq=[masks[ix] for ix in order]
                        view=z if d==0 else dict(z,movies=z['movies'][:,::-1].copy(),departures=z['end_departures'],cap_masks=z['track_masks'][:,-1])
                        for w,(_,pairs,x,_,_,_,_) in enumerate(pairs_from_masks(view,seq,return_masks=True)):
                            pair=np.asarray(pairs,int).reshape(-1,2);x=np.asarray(x,np.float32).reshape(-1,9,4,3)
                            ms=seq[5*w:5*w+5];pts=np.full((5,max(map(len,ms)),2),np.nan)
                            for frame,regions in enumerate(ms):pts[frame,:len(regions)]=np.array([np.argwhere(m).mean(0) for m in regions]).reshape(-1,2)
                            _,pcheck,xcheck=candidates(pts,16)
                            np.testing.assert_array_equal(pair,np.asarray(pcheck,int).reshape(-1,2));np.testing.assert_array_equal(x,np.asarray(xcheck,np.float32).reshape(-1,9,4,3))
                            a=pair_info(pair,x,ms,z['track_masks'][w,::1 if d==0 else -1])
                            old=previous[s,q,j,t,d,w];np.testing.assert_allclose(old['single'],a['native'],atol=1.e-6)
                            np.testing.assert_array_equal(old['valid'],a['ok'])
                            idx=0 if d==0 else 4
                            a['pos']=a.pop('common_positions')[:,idx];a['visible']=a.pop('measured')[:,idx];by[s,t,d,w]=a
            for (s,t,d,w),a in by.items():
                b=by[s,1-t,0,w];matched=np.zeros(len(a['native']),bool)
                if len(a['pos']) and len(b['pos']):
                    hit=(abs(a['pos'][:,None]-b['pos'][None,:])<.0001).all((2,3))|(abs(a['pos'][:,None]-b['pos'][None,:,::-1])<.0001).all((2,3))
                    hit&=a['visible'][:,None]&b['visible'][None,:]
                    hit&=(hit.sum(1)==1)[:,None]&(hit.sum(0)==1)[None,:]
                    i,k=np.where(hit);matched[i]=a['stable'][i]&b['stable'][k]
                banked[s,q,j,t,d,w]={k:a[k] for k in ('initial','stable','switched','foot')}
                banked[s,q,j,t,d,w]['both_stable']=matched
        with gzip.open(root/file.name,'wb',compresslevel=1) as f:pickle.dump(banked,f,protocol=5)
        print(c,rank,flush=True)


def weighted_cut(x,weights):
    order=np.argsort(x);w=weights[order];k=np.searchsorted(np.cumsum(w),.95*w.sum(),side='left')
    return float(x[order[k]])


def summarize(root):
    bank=root.parent/'two-weak-probes-501';movies=load_movies(bank,501)
    trace=dict(load_movies(root,501));assert len(trace)==len(movies)==32
    records={};tails={}
    for ident,rows in movies:
        records[ident]={}
        for (s,q,j,t,d,w),a in rows.items():
            v=trace[ident][s,q,j,t,d,w];eligible=(a['known']&~a['target']&(a['y']==0)) if j else np.ones(len(a['y']),bool)
            bad=eligible&a['valid']&(a['single']>1.5)
            counts=np.array([bad.sum(),(bad&~v['initial']).sum(),(bad&v['switched']).sum(),(bad&v['initial']&~v['stable']&~v['switched']).sum(),
                            (bad&v['stable']).sum(),(bad&v['stable']&(v['foot']>1.5)).sum()])
            assert counts[0]==counts[1:5].sum()
            tails.setdefault(f'{s}_{q}',{}).setdefault(ident,np.zeros(6,int))[:] += counts
            for kind,mask,vals in [('single',eligible&a['valid'],a['single']),('paired',eligible&a['match'],a['paired'])]:
                stable=v['stable'] if kind=='single' else v['both_stable']
                records[ident].setdefault((s,kind),[]).append(np.stack([vals[mask],stable[mask]],axis=1))
        records[ident]={k:np.concatenate(v) for k,v in records[ident].items()}
    for method in ('equal_layout','stable_negative'):
        folds=[]
        for c in range(4):
            keep=[rec for ident,rec in records.items() if (ident-501000000)//200000!=c];cuts={}
            for s in (0,1):
                values=[]
                for key in ('single','paired'):
                    groups=[rec[s,key] for rec in keep]
                    if method=='equal_layout':
                        x=np.concatenate([g[:,0] for g in groups]);w=np.concatenate([np.full(len(g),1/len(g)) for g in groups])
                        values.append(weighted_cut(x,w))
                    else:values.append(float(np.quantile(np.concatenate([g[g[:,1]==1,0] for g in groups]),.95,method='higher')))
                cuts[str(s)]=values
            folds.append(cuts)
        dest=root/method;dest.mkdir(exist_ok=True);(dest/'folds.json').write_text(json.dumps(folds,indent=2)+'\n')
        score_probes(dest,501,movies,folds)
    stats={}
    for key,by in tails.items():
        a=np.stack(list(by.values()));stats[key]=dict(counts=a.sum(0).tolist(),affected_layouts=int((a[:,0]>0).sum()),
            by_layout={str(k):v.tolist() for k,v in by.items() if v[0]})
    (root/'final.json').write_text(json.dumps(dict(fields=['outliers','unknown_initial','switched','ambiguous_later','stable','footprint_above_1_5'],systems=stats),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--cell',type=int);p.add_argument('--fold',type=int)
    a=p.parse_args()
    if a.cell is None:summarize(a.root)
    else:collect(a.root,a.cell,a.fold)
