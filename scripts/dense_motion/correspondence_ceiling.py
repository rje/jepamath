"""Separate missing associations, region localization and missing proposals using physical witnesses."""
import argparse,gzip,json,pickle
from pathlib import Path
import numpy as np
import torch
from dense_motion.rigid_track_tails import frame_info
from dense_motion.two_weak_probes import film,settings,coatings,networks,load_movies,pair_up,score
from dense_motion.motion_evidence_held import window,locations,changed_masks


def trajectories(seq,caps,pair,d,physical):
    frames=[frame_info(m,cap) for m,cap in zip(seq,caps)]
    owner=frames[0][1][pair]
    init=(owner>=0).all(1)&(owner[:,0]!=owner[:,1])
    paths=[];good=[]
    for (pos,mapped),mask in zip(frames,caps):
        cap_to_point=np.full((len(mask),2),np.nan)
        for i,k in enumerate(mapped):
            if k>=0:
                assert np.isnan(cap_to_point[k]).all()
                cap_to_point[k]=np.argwhere(mask[k]).mean(0) if physical else pos[i]
        pt=cap_to_point[owner]
        paths.append(pt);good.append(init&np.isfinite(pt).all((1,2)))
    p=np.stack(paths,axis=1);valid=np.stack(good,axis=1)
    if d:p=p[:,::-1];valid=valid[:,::-1]
    delta=np.linalg.norm(p[:,:,0]-p[:,:,1],axis=-1)
    return dict(pair=pair,pos=p[:,0],ok=valid,dist=np.where(valid,delta,0.)),init


@torch.inference_mode()
def collect(root,c,fold):
    home=root.parent;net=networks(home)
    for p in sorted((home/'two-weak-probes-501').glob('501*.pkl.gz')):
        ident=int(p.name.split('.')[0]);rank=(ident-501000000-c*200000)//1000
        if (ident-501000000)//200000!=c or rank%2!=fold:continue
        with gzip.open(p,'rb') as f:old=pickle.load(f)
        n=3+(rank//4+c)%2;paint=settings(c+101,rank,n,False);coats=coatings(ident,c,rank,False);out={}
        for q,j in np.ndindex(2,2):
            by={}
            for t in (0,1):
                z=film(ident,c,rank,n,paint,coats[q],moving=j,sign=t);flat=z['movies'].reshape(-1,128,128,3);keep=window(z)
                for s,(mark,cut,_) in enumerate(net):
                    heat=mark(torch.from_numpy(flat))[:,0].sigmoid().numpy()
                    masks=[changed_masks(im,z['empty'],keep,locations(h,keep,'centroid',cut)) for im,h in zip(flat,heat)]
                    for d in (0,1):
                        sign=-1 if d else 1
                        for w in range(len(z['movies'])):
                            ms=masks[5*w:5*w+5][::sign];cap=z['track_masks'][w,::sign]
                            rec=old[s,q,j,t,d,w];assert len(ms[0])==rec['n']
                            np.testing.assert_array_equal((ms[0][:,None]&cap[0]).sum((2,3)),rec['ov'])
                            for alg in ('region','foot'):
                                by[s,t,d,w,alg]=trajectories(ms,cap,rec['pair'],d,alg=='foot')
            for (s,t,d,w,alg),(a,init) in by.items():
                other=by[s,1-t,0,w,alg][0];v,ok,pair,matched=pair_up(a,other)
                out[s,q,j,t,d,w,alg]=dict(init=init,single=v,valid=ok,paired=pair,match=matched)
        with gzip.open(root/p.name,'wb',compresslevel=1) as f:pickle.dump(out,f,protocol=5)
        print(c,rank,flush=True)


def evaluate(root):
    home=root.parent;old=load_movies(home/'two-weak-probes-501',501);oracle=dict(load_movies(root,501))
    assert len(old)==len(oracle)==32
    fallback=json.loads((home/'rigid-track-tails/stable_negative/folds.json').read_text())
    base=json.loads((home/'rigid-track-tails/stable_negative/final.json').read_text())
    summary={}
    for alg in ('region','foot'):
        thresholds=[]
        for c in range(4):
            groups={(s,k):[] for s in (0,1) for k in ('single','paired')}
            for i,records in old:
                if (i-501000000)//200000==c:continue
                for key,v in records.items():
                    s,q,j,*_=key;a=oracle[i][*key,alg]
                    neg=(v['known']&~v['target']&(v['y']==0)) if j else np.ones(len(v['y']),bool)
                    for mode,mask in (('single','valid'),('paired','match')):
                        groups[s,mode].extend(a[mode][a['init']&a[mask]&neg])
            thresholds.append({str(s):[float(np.quantile(groups[s,m],.95,method='higher')) for m in ('single','paired')] for s in (0,1)})
        revised=[];coverage={}
        for i,records in old:
            c=(i-501000000)//200000;rows={}
            for key,v in records.items():
                s,q,j,t,d,w=key;a=oracle[i][*key,alg];use=a['init'];row=dict(v)
                for mode,mask,idx in [('single','valid',0),('paired','match',1)]:
                    ratio=thresholds[c][str(s)][idx]/fallback[c][str(s)][idx]
                    row[mask]=np.where(use,a[mask],v[mask]);row[mode]=np.where(use,a[mode],ratio*v[mode])
                rows[key]=row
                if j:
                    cnt=coverage.setdefault(f'{s}_{q}',np.zeros(4,int))
                    cnt+=np.array([len(use),use.sum(),(use&a['valid']).sum(),(use&a['match']).sum()])
            revised.append((i,rows))
        dest=root/alg;dest.mkdir(exist_ok=True);score(dest,501,revised,thresholds)
        result=json.loads((dest/'final.json').read_text())
        gates={}
        for s in (0,1):
            ok=True
            for q in (0,1):
                k=f'{s}_{q}_two';gain=result['systems'][k]['joint'][0]-base['systems'][k]['joint'][0]
                cnt=coverage[f'{s}_{q}']
                ok &= gain>=(.10 if q else -.05) and cnt[2]/cnt[1]>=.90
            gates[s]=bool(ok)
        summary[alg]=dict(gates=gates,coverage={k:v.tolist() for k,v in coverage.items()},thresholds=thresholds)
    (root/'final.json').write_text(json.dumps(summary,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--cell',type=int);p.add_argument('--fold',type=int);a=p.parse_args()
    if a.cell is None:evaluate(a.root)
    else:collect(a.root,a.cell,a.fold)
