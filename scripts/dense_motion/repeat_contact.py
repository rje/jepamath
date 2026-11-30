"""Recover abstentions with a recorded opposite-direction contact on the same region."""
import argparse,gzip,json,pickle
from pathlib import Path
import numpy as np
from dense_motion.contact_teacher import labels


def assess(root,panel):
    lock=json.loads((root.parent/'contact-unscreened-507/first-cuts.json').read_text())
    data={}
    for p in sorted(root.glob(f'{panel}*.pkl.gz')):
        ident=int(p.name.split('.')[0]);cell=(ident-panel*1000000)//200000
        cuts=lock['held_camera'][cell] if panel==507 else lock['all']
        with gzip.open(p,'rb') as f:_,rows=pickle.load(f)
        layout={}
        for (s,q,w,sign),r in rows.items():
            cut=cuts[str(s)];other=rows[s,q,w,-sign]
            np.testing.assert_array_equal(r['positions'],other['positions'])
            pair,first,ok=labels(r['response'],cut)
            op,second,offered=labels(other['response'],cut)
            np.testing.assert_array_equal(pair,op)
            ask=np.unique(pair[~ok]);take=~ok&offered
            new=ok|take;pred=np.where(ok,first,second)
            # The no-new-information control replays the same ordinary response.
            np.testing.assert_array_equal(ok|(~ok&ok),ok)
            i,j=r['owner'][pair].T
            truth=r['tr'][i]==r['tr'][j];valid=(i>=0)&(j>=0)&(i!=j)&(r['tr']>=0).all()
            both=new&valid
            values=[len(r['positions']),len(ask),1,valid.sum(),(valid&ok).sum(),(take&valid).sum(),
                    (both&truth&pred).sum(),(both&~truth&pred).sum(),(both&truth&~pred).sum(),(both&~truth&~pred).sum(),
                    ((first!=second)&ok&offered&valid).sum(),(ok&offered&valid).sum()]
            layout.setdefault(f'{s}_{q}',np.zeros(len(values),int))[:]+=values
        for k,v in layout.items():data.setdefault(k,[]).append(v)
    N=32 if panel==507 else 64
    for v in data.values():v.extend([np.zeros(12,int) for _ in root.glob(f'{panel}*.rejected')])
    assert len(data['0_0'])==N
    boot=np.random.default_rng(panel).integers(N,size=(10000,N));out={};gates={}
    def metrics(a):
        original,extra,worlds,valid,initial,resolved,tp,fp,fn,tn,conflict,paired=a.T
        return np.stack((original/worlds,extra/worlds,resolved/valid,(initial+resolved)/valid,
                         tp/(tp+fn),tn/(fp+tn),tp/(tp+fp),tn/(tn+fn),conflict/paired),axis=-1)
    names=['base_actions','extra_actions','coverage_gain','coverage','sensitivity','specificity','positive_precision','negative_precision','repeat_disagreement']
    baseline=json.loads((root/'first-teacher.json').read_text())
    for k,rows in data.items():
        arr=np.array(rows);total=arr.sum(0);est=metrics(total)
        assert total[4]==baseline['systems'][k]['counts'][2]
        ci=np.quantile(metrics(arr[boot].sum(1)),[.025,.975],axis=0)
        out[k]={n:[e,*iv] for n,e,iv in zip(names,est,ci.T)};out[k]['counts']=total.tolist()
        gates[k]=bool(est[3]>=.90 and (est[4:8]>=.95).all())
    (root/'repeat.json').write_text(json.dumps(dict(gates=gates,systems=out),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--panel',type=int,required=True)
    a=p.parse_args();assess(a.root,a.panel)
