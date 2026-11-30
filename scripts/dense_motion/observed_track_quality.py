"""Check whether visible mask changes identify an unreliable motion measurement."""
import argparse,gzip,json,pickle
from pathlib import Path
import numpy as np
import torch
from dense_motion.two_weak_probes import film,settings,coatings,networks,load_movies,score
from dense_motion.motion_evidence_held import window,locations,changed_masks,pairs_from_masks


def measure(seq,frames,pair,x):
    pos=[np.array([np.argwhere(m).mean(0) for m in ms]).reshape(-1,2) for ms in seq]
    mid=pos[0][pair].mean(1);path=x[:,:5,:2,:2]*32+mid[:,None,None]
    tracked=x[:,:5,:2,2]>0;ok=tracked.all(2)
    areas=[];colors=[]
    for t,(ms,im,pts) in enumerate(zip(seq,frames,pos)):
        hist=[];sizes=[]
        for mask in ms:
            rgb=(im[mask].astype(int)//64);bins=16*rgb[:,0]+4*rgb[:,1]+rgb[:,2]
            sizes.append(len(bins));hist.append(np.bincount(bins,minlength=64)/len(bins))
        if len(pts):
            diff=abs(path[:,t,:,None]-pts);match=(diff<.0001).all(-1)
            # Nearest center with the same measured coordinates; exact ties carry no unique surface.
            unique=match.sum(-1)==1
            if np.any(tracked[:,t]&~unique):
                ok[:,t]&=unique.all(1)
            ix=match.argmax(-1);areas.append(np.asarray(sizes)[ix]);colors.append(np.asarray(hist)[ix])
        else:
            areas.append(np.ones((len(pair),2)));colors.append(np.zeros((len(pair),2,64)))
    a=np.stack(areas,axis=1);h=np.stack(colors,axis=1)
    size=np.where(ok[:,:,None],abs(np.log2(a/a[:,:1])),0).max((1,2))
    color=np.where(ok[:,:,None],abs(h-h[:,:1]).sum(-1)*.5,0).max((1,2))
    return np.column_stack((size,color,1-ok.mean(1))),path,tracked.all(2)


@torch.inference_mode()
def collect(root,c,fold):
    home=root.parent;nets=networks(home);bank=home/'two-weak-probes-501'
    for p in sorted(bank.glob('501*.pkl.gz')):
        ident=int(p.name.split('.')[0]);rank=(ident-501000000-c*200000)//1000
        if (ident-501000000)//200000!=c or rank%2!=fold:continue
        with gzip.open(p,'rb') as f:previous=pickle.load(f)
        n=3+(rank//4+c)%2;paint=settings(c+101,rank,n,False);coats=coatings(ident,c,rank,False)
        out={}
        for q,j in np.ndindex(2,2):
            by={}
            for t in (0,1):
                z=film(ident,c,rank,n,paint,coats[q],moving=j,sign=t);flat=z['movies'].reshape(-1,128,128,3);keep=window(z)
                for s,(mark,cut,_) in enumerate(nets):
                    heat=mark(torch.from_numpy(flat))[:,0].sigmoid().numpy()
                    masks=[changed_masks(im,z['empty'],keep,locations(h,keep,'centroid',cut)) for im,h in zip(flat,heat)]
                    for d in (0,1):
                        view=z if d==0 else dict(z,movies=z['movies'][:,::-1].copy(),departures=z['end_departures'],cap_masks=z['track_masks'][:,-1])
                        order=np.arange(len(masks)).reshape(-1,5)[:,::1 if d==0 else -1].ravel()
                        seq=[masks[i] for i in order]
                        for w,(_,pairs,x,_,_,_,_) in enumerate(pairs_from_masks(view,seq,return_masks=True)):
                            pair=np.asarray(pairs,int).reshape(-1,2);x=np.asarray(x,np.float32).reshape(-1,9,4,3)
                            feat,path,vis=measure(seq[5*w:5*w+5],view['movies'][w],pair,x);ix=0 if d==0 else 4
                            by[s,t,d,w]=feat,path[:,ix],vis[:,ix]
            for (s,t,d,w),(a,pa,va) in by.items():
                b,pb,vb=by[s,1-t,0,w]
                other=np.full(a.shape,np.nan)
                if len(pa) and len(pb):
                    hit=(abs(pa[:,None]-pb[None])<.0001).all((2,3))|(abs(pa[:,None]-pb[None,:,::-1])<.0001).all((2,3))
                    hit&=va[:,None]&vb[None];hit&=(hit.sum(1)==1)[:,None]&(hit.sum(0)==1)[None]
                    i,k=np.where(hit);other[i]=b[k]
                assert np.isfinite(other[previous[s,q,j,t,d,w]['match']]).all()
                out[s,q,j,t,d,w]=a,other
        with gzip.open(root/p.name,'wb',compresslevel=1) as f:pickle.dump(out,f,protocol=5)
        print(c,rank,flush=True)


def estimate(records,labels,ids):
    models={}
    for s in (0,1):
        vals=[]
        for i in ids:
            for key,(a,_) in records[i].items():
                if key[0]==s:vals.extend(a[labels[i][key]['stable']])
        a=np.array(vals);scales=np.maximum(np.quantile(a,.90,axis=0,method='higher'),.05)
        cutoff=np.quantile((a/scales).max(1),.95,method='higher')
        models[str(s)]=dict(scales=scales.tolist(),cutoff=float(cutoff))
    return models


def assess(root):
    home=root.parent;source=home/'rigid-track-tails';base=home/'two-weak-probes-501'
    movies=load_movies(base,501);ids=[i for i,_ in movies]
    records=dict(load_movies(root,501));labels=dict(load_movies(source,501));assert len(records)==len(labels)==len(movies)==32
    folds=[estimate(records,labels,[i for i in ids if (i-501000000)//200000!=c]) for c in range(4)]
    cuts=json.loads((source/'stable_negative/folds.json').read_text())
    stats=np.zeros((2,6),int)
    for i,rows in movies:
        c=(i-501000000)//200000
        for key,v in rows.items():
            s,q,j,*_=key;a,b=records[i][key];m=folds[c][str(s)]
            good=(a/m['scales']).max(1)<=m['cutoff'];comp=(b/m['scales']).max(1)<=m['cutoff']
            st=labels[i][key]['stable']
            neg=(v['known']&~v['target']&(v['y']==0)) if j else np.ones(len(st),bool)
            high=neg&v['valid']&(v['single']>1.5)
            stats[s]+=np.array([st.sum(),(st&good).sum(),(~st).sum(),(~st&~good).sum(),high.sum(),(high&~good).sum()])
            v['valid']=v['valid']&good;v['match']=v['match']&good&comp
    dest=root/'behavior';dest.mkdir(exist_ok=True);score(dest,501,movies,cuts)
    prev=json.loads((source/'stable_negative/final.json').read_text());new=json.loads((dest/'final.json').read_text())
    gates={}
    for s in (0,1):
        a=stats[s];ok=a[1]/a[0]>=.90 and a[3]/a[2]>=.40
        for q in (0,1):
            k=f'{s}_{q}_two';m=prev['signals'][k];v=new['signals'][k]
            ok &= v[3]/v[2]>=m[3]/m[2]-.05 and new['systems'][k]['joint'][0]>=prev['systems'][k]['joint'][0]-.05
            if (s,q)==(0,1):ok &= v[5]/v[4]<=m[5]/m[4]-.02
        gates[s]=bool(ok)
    (root/'final.json').write_text(json.dumps(dict(gates=gates,stats=stats.tolist(),fields=['stable','stable_kept','unstable','unstable_flagged','large_negatives','large_flagged'],models=folds),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--cell',type=int);p.add_argument('--fold',type=int);a=p.parse_args()
    if a.cell is None:assess(a.root)
    else:collect(a.root,a.cell,a.fold)
