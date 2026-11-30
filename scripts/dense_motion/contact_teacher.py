"""Audit RGB contact votes for passive pair supervision using independent filmed departures."""
import argparse,gzip,json,pickle
from pathlib import Path
import numpy as np


def labels(response,cut):
    votes=response>cut
    pair=np.transpose(np.triu_indices(len(votes),1))
    i,j=pair.T
    admitted=votes[i,i]&votes[j,j]&(votes[i,j]==votes[j,i])
    return pair,votes[i,j],admitted


def assess(root,panel,first=False):
    locked=json.loads((root.parent/('contact-unscreened-507/first-cuts.json' if first else 'local-contact-507/cuts.json')).read_text())
    data={}
    for path in sorted(root.glob(f'{panel}*.pkl.gz')):
        ident=int(path.name.split('.')[0]);c=(ident-panel*1000000)//200000
        cuts=locked['held_camera'][c] if panel==507 else locked['all']
        with gzip.open(path,'rb') as f:_,rows=pickle.load(f)
        obs={}
        for (s,q,w,sign),r in rows.items():
            pair,join,admit=labels(r['response'],cuts[str(s)])
            i,j=r['owner'][pair].T
            verified=(i>=0)&(j>=0)&(i!=j)&(r['tr']>=0).all()
            together=r['tr'][i]==r['tr'][j];take=admit&verified
            sums=np.array([len(pair),verified.sum(),take.sum(),(take&together&join).sum(),
                           (take&~together&join).sum(),(take&together&~join).sum(),(take&~together&~join).sum()])
            obs.setdefault(f'{s}_{q}',np.zeros(7,int))[:]+=sums
        for key,v in obs.items():data.setdefault(key,[]).append(v)
    N=32 if panel==507 else 64
    for v in data.values():v.extend([np.zeros(7,int) for _ in root.glob(f'{panel}*.rejected')])
    assert len(data['0_0'])==N
    boot=np.random.default_rng(panel).integers(N,size=(10000,N))
    def metrics(arr):
        all_pairs,verified,take,tp,fp,fn,tn=arr.T
        return np.stack((verified/all_pairs,take/verified,tp/(tp+fn),tn/(tn+fp),tp/(tp+fp),tn/(tn+fn)),axis=-1)
    result={};gates={}
    names=['verified_fraction','offered','sensitivity','specificity','positive_precision','negative_precision']
    for key,v in data.items():
        a=np.asarray(v);total=a.sum(0)
        estimates=metrics(total);ci=np.quantile(metrics(a[boot].sum(1)),[.025,.975],axis=0)
        result[key]={k:[float(e),float(l),float(h)] for k,e,(l,h) in zip(names,estimates,ci.T)}
        result[key]['counts']=total.tolist()
        gates[key]=bool(estimates[1]>=.90 and (estimates[2:]>=.95).all())
    (root/('first-teacher.json' if first else 'teacher.json')).write_text(json.dumps(dict(gates=gates,systems=result),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--panel',type=int,required=True)
    p.add_argument('--first-calibrated',action='store_true');a=p.parse_args();assess(a.root,a.panel,a.first_calibrated)
