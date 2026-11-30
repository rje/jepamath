"""Test target-response binding and the information available from one recorded contact."""
import argparse,gzip,json,pickle
from pathlib import Path
import numpy as np
from dense_motion.local_contact import partition,components,label_graph


def assess(root,panel,first=False):
    cuts=json.loads((root.parent/('contact-unscreened-507/first-cuts.json' if first else 'local-contact-507/cuts.json')).read_text())
    scores={};details={}
    for p in sorted(root.glob(f'{panel}*.pkl.gz')):
        ident=int(p.name.split('.')[0]);cell=(ident-panel*1000000)//200000
        with gzip.open(p,'rb') as f:_,rows=pickle.load(f)
        obs={}
        for (s,q,w,sign),r in rows.items():
            cut=(cuts['held_camera'][cell] if panel==507 else cuts['all'])[str(s)]
            x=r['response'];n=len(x);pix=r['positions']
            order=np.lexsort((pix[:,1],pix[:,0]))
            wrong=x.copy();wrong[order]=x[np.roll(order,-1)]
            for name in ('exhaustive','yoked','one'):
                if name=='one':
                    predicted=np.zeros_like(x,dtype=bool)
                    if n:
                        i=order[0]
                        if x[i,i]>cut:predicted[i]=predicted[:,i]=x[i]>cut
                    pair=np.transpose(np.triu_indices(n,1));join=predicted[pair[:,0],pair[:,1]]
                    count=components(n,pair[join])[0]
                else:pair,join,count=partition(x if name=='exhaustive' else wrong,cut)
                tr=r['tr'];right=(tr>=0).all() and count==len(set(tr))
                group=right and label_graph(n,pair,join,r['anchor'],r['ov'],r['area'],tr)
                obs.setdefault(f'{s}_{q}_{name}',[]).append([bool(group),bool(right)])
        for k,a in obs.items():scores.setdefault(k,[]).append([*np.all(a,axis=0),*np.mean(a,axis=0)])
    subject=json.loads((root/('first-calibrated.json' if first else 'final.json')).read_text());N=subject['layouts']
    for v in scores.values():v.extend([[0]*4 for _ in range(subject.get('unrenderable',0))])
    assert N==len(scores['0_0_one'])
    boot=np.random.default_rng(panel).integers(N,size=(10000,N))
    for k,a in scores.items():
        x=np.array(a);base=np.array(scores[k[:4]+'exhaustive']);delta=(base-x)[:,0];est=int(x[:,0].sum())
        if k.endswith('exhaustive'):assert est==subject['systems'][k[:3]]['complete']
        details[k]=dict(complete=est,count_only=int(x[:,1].sum()),per_world=x[:,2].mean(),
            exhaustive_gain=[delta.mean(),*np.quantile(delta[boot].mean(1),[.025,.975])])
    (root/('first-specificity.json' if first else 'specificity.json')).write_text(json.dumps(details,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--panel',type=int,required=True)
    p.add_argument('--first-calibrated',action='store_true');a=p.parse_args();assess(a.root,a.panel,a.first_calibrated)
