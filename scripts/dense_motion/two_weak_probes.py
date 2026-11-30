"""Can differently oriented weak probes recover independent groups from ordinary region tracks?"""
import argparse,gzip,json,pickle
from functools import partial
from pathlib import Path
import numpy as np
import torch
from dense_motion.gap_variation_data import networks,views
from dense_motion.motion_evidence_held import (settings,coatings,build_chain,Reject,painted_owners,center,components,bounds)
from dense_motion.connector_coat_data import label_graph


def film(ident,c,rank,n,paint,coat,edit=False,*,moving,sign):
    return build_chain(ident,c,rank,(.85,1.15)[(rank//2+c)%2],True,n,graph=('bend','branch')[(rank+c)%2] if n==4 else None,
        nudge=bool(moving),nudge_scale=.48,turn_scale=(-1,1)[(sign+rank+c)%2],cap_evidence=True,track_evidence=True,
        end_departures=True,paint_override=paint,link_paint=coat,require_cap_visibility=not edit)


def record(pair,x,ms,caps,tr,y,app,d):
    n=len(ms);ys,xs=np.array([center(m) for m in caps]).T
    anchor=np.where(ms[:,ys,xs],np.arange(n)[:,None],-1).max(0,initial=-1)
    ov=(ms[:,None]&caps).sum((2,3));area=caps.sum((1,2))
    matched=(2*ov>=area)&(2*ov>=ms.sum((1,2))[:,None])
    matched &= (matched.sum(0)==1)[None,:] & (matched.sum(1)==1)[:,None]
    owner=np.where(matched.any(1),matched.argmax(1),-1)[pair]
    known=(owner>=0).all(1)&(owner[:,0]!=owner[:,1])&(tr[owner]>=0).all(1)&np.isfinite(y)
    target=tr[owner[:,0]]!=tr[owner[:,1]]
    mid=np.array([np.argwhere(m).mean(0) for m in ms]).reshape(-1,2)[pair].mean(1)
    common_first=x[:,:5] if d==0 else x[:,4::-1]
    endpoints=common_first[:,:,:2,:2]*32+mid[:,None,None,:]
    ok=(common_first[:,:,:2,2]>0).all(2)
    distances=np.linalg.norm(endpoints[:,:,0]-endpoints[:,:,1],axis=2)
    return dict(n=n,pair=pair,area=area,ov=ov,anchor=anchor,tr=tr,y=y,app=app,known=known,target=target,pos=endpoints[:,0],ok=ok,dist=distances)


def ranges(values,ok):
    valid=ok.sum(1)>=3
    dist=np.zeros(len(ok))
    if valid.any():
        dist[valid]=np.where(ok[valid],values[valid],-np.inf).max(1)-np.where(ok[valid],values[valid],np.inf).min(1)
    return dist,valid


def pair_up(a,b):
    av,ao=ranges(a['dist'],a['ok']);v=av.copy();matched=np.zeros(len(av),bool)
    duplicate,_=ranges((a['dist']+a['dist'])/2,a['ok'])
    np.testing.assert_array_equal(duplicate,av)
    if len(av) and len(b['pair']):
        hit=np.zeros((len(av),len(b['pair'])),bool)
        for order in (1,-1):
            hit |= (abs(a['pos'][:,None]-b['pos'][None,:,::order])<.0001).all((2,3))
        hit &= a['ok'][:,0,None]&b['ok'][None,:,0]
        hit &= (hit.sum(0)==1)[None,:]&(hit.sum(1)==1)[:,None]
        i,j=np.where(hit)
        avg,ok=ranges((a['dist'][i]+b['dist'][j])/2,a['ok'][i]&b['ok'][j])
        v[i[ok]]=avg[ok];matched[i[ok]]=True
    return av,ao,v,matched


@torch.inference_mode()
def collect(root,panel,c,fold):
    nets=networks(root.parent)
    for rank in range(fold,8 if panel==501 else 16,2):
        n=3+(rank//4+c)%2;paint=settings(c+101,rank,n,panel!=501)
        for attempt in range(1000):
            ident=panel*1000000+c*200000+rank*1000+attempt;coats=coatings(ident,c,rank,panel!=501)
            try:
                clips={(q,j,t):film(ident,c,rank,n,paint,coats[q],moving=j,sign=t) for q,j,t in np.ndindex(2,2,2)}
                break
            except Reject:continue
        else:raise RuntimeError((panel,c,rank))
        for q,j,t in np.ndindex(2,2,2):
            np.testing.assert_array_equal(clips[q,j,t]['movies'][:,0],clips[q,0,0]['movies'][:,0])
        truth=np.array([[[painted_owners(clips[q,j,t],ident,c,rank,paint,coats[q],partial(film,moving=j,sign=t))
                         for t in (0,1)] for j in (0,1)] for q in (0,1)])
        rows={}
        for q,j in np.ndindex(2,2):
            by={}
            for t in (0,1):
                z=clips[q,j,t]
                for s,d,w,k,pair,x,y,ms,caps,_,app in views(z,nets):
                    tr=truth[q,j,t,d,w].copy()
                    if (truth[:,:,:,:,w]!=tr).any() or len(set(tr))!=len(z['departures'][w]):tr[:]=-1
                    by[s,t,d,w]=record(pair,x,ms,caps,tr,y,app,d)
            for (s,t,d,w),a in by.items():
                single,ok,paired,match=pair_up(a,by[s,1-t,0,w])
                rows[s,q,j,t,d,w]={k:a[k] for k in ('n','pair','area','ov','anchor','tr','y','app','known','target')}
                rows[s,q,j,t,d,w].update(single=single,valid=ok,paired=paired,match=match)
        dest=root/f'{ident}.pkl.gz';tmp=dest.with_suffix('.partial')
        with gzip.open(tmp,'wb',compresslevel=1) as f:pickle.dump(rows,f,protocol=5)
        tmp.replace(dest);print(c,rank,ident,flush=True)


def calibrate(movies):
    thresholds={}
    for s in (0,1):
        a=[];b=[]
        for _,rows in movies:
            for (seed,q,j,t,d,w),v in rows.items():
                if seed!=s:continue
                include=(v['known']&~v['target']&(v['y']==0)) if j else np.ones(len(v['y']),bool)
                a.extend(v['single'][include&v['valid']]);b.extend(v['paired'][include&v['match']])
        thresholds[str(s)]=[float(np.quantile(values,.95,method='higher')) for values in (a,b)]
    return thresholds


def load_movies(root,panel):
    movies=[]
    for file in sorted(root.glob(f'{panel}*.pkl.gz')):
        with gzip.open(file,'rb') as f:movies.append((int(file.name.split('.')[0]),pickle.load(f)))
    return movies


def score(root,panel,movies=None,thresholds_override=None):
    if movies is None:movies=load_movies(root,panel)
    N=32 if panel==501 else 64;assert len(movies)==N
    def cell(i):return (i-panel*1000000)//200000
    if thresholds_override is not None:
        folds=thresholds_override
    elif panel==501:
        folds=[calibrate([(i,v) for i,v in movies if cell(i)!=c]) for c in range(4)]
        locked=calibrate(movies)
        (root/'thresholds.json').write_text(json.dumps(dict(all_layouts=locked,omit_camera=folds),indent=2)+'\n')
    else:
        prev=json.loads((root.parent/'two-weak-probes-501/thresholds.json').read_text())
        folds=[prev['all_layouts']]*4
    joint={};signals={};quality=[np.zeros(2,int) for _ in (0,1)];verify=[]
    for ident,records in movies:
        obs={};known=True
        for (s,q,j,t,d,w),v in records.items():
            sole,paired=folds[cell(ident)][str(s)];y=v['y'];tr=v['tr'];known &= (tr>=0).all()
            quality[s]+=np.array([v['known'].sum(),(v['known'] & (y==v['target'])).sum()])
            if not j:continue
            one=v['valid']&(v['single']>sole);mat=v['match']
            two=np.where(mat,v['paired']>paired,one);floor=np.where(mat,v['paired']>sole,one)
            for name,veto in [('one',one),('two',two),('same_cut',floor),('lift',y==1)]:
                join=(v['app']<.5)&~veto if name!='lift' else y==0
                count=components(v['n'],v['pair'][join])[0]
                right=(tr>=0).all() and count==len(set(tr)) and label_graph(v['n'],v['pair'],join,v['anchor'],v['ov'],v['area'],tr)
                obs.setdefault((s,q,name),[[],[]])[t].append(right)
                pos=v['known']&v['target'];neg=v['known']&~v['target']
                sig=signals.setdefault(f'{s}_{q}_{name}',np.zeros(6,int));sig+=np.array([len(y),mat.sum(),pos.sum(),(pos&veto).sum(),neg.sum(),(neg&veto).sum()])
        verify.append(bool(known))
        for (s,q,name),both in obs.items():joint.setdefault(f'{s}_{q}_{name}',[]).append([all(both[0]) and all(both[1]),all(both[0]),all(both[1]),np.mean(both)])
    boot=np.random.default_rng(panel).integers(N,size=(10000,N));stat={};gates={}
    for k,v in joint.items():stat[k]={p:bounds(a,boot) for p,a in zip(('joint','turn_a','turn_b','per_world'),np.array(v).T)}
    for s in (0,1):
        ok=np.mean(verify)>=.95 and quality[s][1]/quality[s][0]>=.95
        for q in (0,1):
            a,b=(signals[f'{s}_{q}_{m}'] for m in ('one','two'))
            delta=bounds(np.array(joint[f'{s}_{q}_two'])[:,0]-np.array(joint[f'{s}_{q}_one'])[:,0],boot)
            stat[f'{s}_{q}_gain']=delta
            if panel==501:ok &= b[1]/b[0]>=.85 and b[5]/b[4]-a[5]/a[4]<=.02 and (q!=1 or b[3]/b[2]-a[3]/a[2]>=.05)
            else:ok &= (delta[0]>=.10 and delta[1]>0) if q==1 else delta[0]>=-.05
        gates[s]=bool(ok)
    (root/'final.json').write_text(json.dumps(dict(verified=sum(verify),quality=[a.tolist() for a in quality],gates=gates,systems=stat,
        signal_fields=['all','matched','verified_separate','separate_veto','verified_same','same_veto'],signals={k:v.tolist() for k,v in signals.items()}),indent=2)+'\n')
    np.savez_compressed(root/'layouts.npz',ids=[i for i,_ in movies],**{k:np.array(v) for k,v in joint.items()})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--panel',type=int,choices=(501,502,503,506),required=True);p.add_argument('--cell',type=int);p.add_argument('--fold',type=int,choices=(0,1))
    a=p.parse_args()
    if a.cell is None:score(a.root,a.panel)
    else:collect(a.root,a.panel,a.cell,a.fold)
