"""Compare signed and unsigned ordered changes of the same tracked cap distances."""
import argparse
import json
import warnings
from pathlib import Path
import numpy as np
import torch

from dense_motion.localized_probes import read,source,LocalCenter
from dense_motion.two_weak_probes import load_movies,ranges,score


def changes(dist,ok):
    baseline,valid=ranges(dist,ok)
    ordered=(ok[:,:3].sum(1)>=2)&ok[:,-1]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        delta=dist[:,-1]-np.nanmedian(np.where(ok[:,:3],dist[:,:3],np.nan),axis=1)
    return np.stack((baseline,np.where(ordered,abs(delta),baseline),np.where(ordered,delta,baseline))),valid,ordered


def signals(a,b):
    first,valid,ordered=changes(a['dist'],a['ok'])
    two=first.copy();matched=np.zeros(len(valid),bool);paired_order=ordered.copy()
    if len(valid) and len(b['pair']):
        hit=np.zeros((len(valid),len(b['pair'])),bool)
        for direction in (1,-1):
            hit|=(abs(a['pos'][:,None]-b['pos'][None,:,::direction])<.0001).all((2,3))
        hit&=a['ok'][:,0,None]&b['ok'][None,:,0]
        hit&=(hit.sum(0)==1)[None]&(hit.sum(1)==1)[:,None]
        i,j=np.where(hit)
        values,available,both_ordered=changes((a['dist'][i]+b['dist'][j])/2,a['ok'][i]&b['ok'][j])
        selected=i[available]
        matched[selected]=True;two[:,selected]=values[:,available];paired_order[selected]=both_ordered[available]
    return first,two,valid,matched,ordered,paired_order


@torch.inference_mode()
def run(root):
    cache=root.parent/'localized-probes'
    ck=root.parent/'precise-centers-505/results'
    models=[]
    for s in (0,1):
        net=LocalCenter()
        net.load_state_dict(torch.load(ck/f'{s}-fractional-8000.pt',map_location='cpu',weights_only=True))
        models.append(net.eval())
    panels=load_movies(source(cache,501),501)
    audit=dict(load_movies(root.parent/'rigid-track-tails',501))
    support=np.zeros((2,2),int)
    for ident,records in panels:
        z=read(cache/f'{ident}.pkl.gz');points=z['origin'].astype(float)
        for s in (0,1):
            select=np.flatnonzero(z['seed']==s)
            for chunk in np.array_split(select,(len(select)+255)//256):
                points[chunk]+=models[s](torch.from_numpy(z['x'][chunk])).numpy()
        entries={}
        for k,v in z['rows'].items():
            idx=v['indices']
            coords=np.where((idx>=0)[...,None],points[idx],v['native'])
            entries[k]=dict(v,dist=np.linalg.norm(coords[:,:,0]-coords[:,:,1],axis=-1))
        for k,rec in records.items():
            s,q,j,t,d,w=k
            one,two,valid,match,order,both=signals(entries[k],entries[s,q,j,1-t,0,w])
            np.testing.assert_array_equal(valid,rec['valid'])
            np.testing.assert_array_equal(match,rec['match'])
            rec['observations']=(one,two)
            support[0]+=[(valid&~order).sum(),valid.sum()]
            support[1]+=[(match&~both).sum(),match.sum()]
    report={}
    for arm,name in enumerate(('range','absolute','signed')):
        folds=[]
        for c in [0,1,2,3,None]:
            vals={(s,m):[] for s,m in np.ndindex(2,2)}
            for ident,records in panels:
                if (ident-501000000)//200000==c:continue
                for k,r in records.items():
                    s,q,j,*_=k
                    neg=r['known']&~r['target']&(r['y']==0) if j else np.ones(len(r['y']),bool)
                    for m,(ok,stable) in enumerate([('valid','stable'),('match','both_stable')]):
                        vals[s,m].extend(r['observations'][m][arm,neg&r[ok]&audit[ident][k][stable]])
            folds.append({str(s):[float(np.quantile(vals[s,m],.95,method='higher')) for m in (0,1)] for s in (0,1)})
        if name=='range':
            old=json.loads((cache/'locked.json').read_text())['fractional']
            for s in old:np.testing.assert_allclose(folds[-1][s],old[s],atol=1e-9)
        for _,records in panels:
            for r in records.values():r['single'],r['paired']=(v[arm] for v in r['observations'])
        dest=root/name;dest.mkdir(exist_ok=True)
        score(dest,501,panels,folds[:4])
        report[name]=dict(locked=folds[-1],folds=folds[:4])
    res={a:json.loads((root/a/'final.json').read_text()) for a in report}
    gates={}
    for s in (0,1):
        gains=[]
        for q in (0,1):
            k=f'{s}_{q}_two'
            gains.append(round(32*(res['signed']['systems'][k]['joint'][0]-res['range']['systems'][k]['joint'][0])))
        a,b=[res[name]['signals'][f'{s}_1_two'] for name in ('range','signed')]
        gates[s]=gains[0]>=-1 and gains[1]>=3 and b[5]/b[4]-a[5]/a[4]<=.02
    (root/'final.json').write_text(json.dumps(dict(gates=gates,fallback=support.tolist(),thresholds=report),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path)
    root=p.parse_args().root;root.mkdir(exist_ok=True);run(root)
