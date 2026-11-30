"""Change exactly one physical join and compare ordinary predictions for the same cap pair."""
import argparse
import json
from pathlib import Path
import numpy as np
from dense_motion.connector_coat_score import system,scores,bounds


def run(root,s):
    by={};out={}
    networks={a:system(root,s,a) for a in ('tray','varied')}
    for c in range(4):
        z=np.load(root/f'{c}.npz');rows=z['pairs'];rows=rows[rows[:,1]==s]
        pics=np.load(root/f'paired-{c}-{s}.npz')['pictures'];world=z['world'];assert len(rows)==len(pics)
        for arm,net in networks.items():
            for q in (0,1):
                prob=scores(net,pics[:,q],'full')
                for ident in z['ids']:
                    lookup={(int(d),int(w),int(u),int(v)):i for i in np.flatnonzero(rows[:,0]==ident) for d,w,u,v in [rows[i,2:6]]}
                    n=int(world[world[:,0]==ident][0,5]);changes=[];same=[]
                    for (d,w,u,v),i in lookup.items():
                        for bit in range(n-1):
                            other=w|(1<<bit)
                            if other==w:continue
                            j=lookup.get((d,other,u,v))
                            if j is None:continue
                            if rows[i,6]!=rows[j,6]:
                                assert rows[i,6]==0 and rows[j,6]==1
                                changes.append([prob[j]>prob[i],prob[i]<.5<=prob[j],float(prob[j]-prob[i])])
                            else:
                                same.append((prob[i]<.5)==(prob[j]<.5))
                    by.setdefault((arm,q),[]).append([len(changes),len(same),*(np.mean(changes,axis=0) if changes else [np.nan]*3),np.mean(same) if same else np.nan])
    for (arm,q),vals in by.items():
        v=np.array(vals)
        assert len(v)==64
        item=dict(changed=int(v[:,0].sum()),unchanged=int(v[:,1].sum()),layouts_with_change=int((v[:,0]>0).sum()),layouts_with_unchanged=int((v[:,1]>0).sum()))
        for j,k in enumerate(('ranked','both_correct','probability_change','stable_if_ownership_unchanged'),2):
            a=v[np.isfinite(v[:,j]),j];boot=np.random.default_rng(486701).integers(len(a),size=(10000,len(a)))
            item[k]=bounds(a,boot)
        out[f'{arm}_{q}']=item
    (root/f'release-{s}.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('seed',type=int);a=p.parse_args();run(a.root,a.seed)
