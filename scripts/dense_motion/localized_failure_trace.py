"""Apply evaluator-only corrections to motion vetoes on unchanged ordinary query graphs."""
import json
from pathlib import Path
import argparse
import numpy as np

from dense_motion.localized_probes import read,source
from dense_motion.two_weak_probes import load_movies,components
from dense_motion.connector_coat_data import label_graph

NAMES=('fractional','missing_veto','spurious_veto','both','lift')

def trace(root):
    panels=load_movies(source(root,506),506)
    distances=read(root/'fractional-motion.pkl.gz')
    cuts=json.loads((root/'locked.json').read_text())['fractional']
    gold=np.load(root/'fractional/layouts.npz')
    boot=np.random.default_rng(506).integers(64,size=(10000,64))
    counts={};complete={};out={}
    for ident,rows in panels:
        local={}
        for k,r in rows.items():
            s,q,j,*_=k
            if not j:continue
            single,paired=distances[ident][k]
            c0,c1=cuts[str(s)]
            veto=np.where(r['match'],paired>c1,r['valid']&(single>c0))
            y=r['y'];app=r['app']<.5;tr=r['tr']
            assert np.isin(y[np.isfinite(y)],[0,1]).all()
            joins=[app&~veto,app&~(veto|(y==1)),app&~(veto&(y!=0)),app&~((veto|(y==1))&(y!=0)),y==0]
            for name,join in zip(NAMES,joins):
                count=(tr>=0).all() and components(r['n'],r['pair'][join])[0]==len(set(tr))
                group=count and label_graph(r['n'],r['pair'],join,r['anchor'],r['ov'],r['area'],tr)
                record=local.setdefault((s,q,name),[True,True])
                record[0]&=count;record[1]&=group
        for k,(count,group) in local.items():
            counts.setdefault(k,[]).append(bool(count))
            complete.setdefault(k,[]).append(bool(group))
    np.testing.assert_array_equal(gold['ids'],[i for i,_ in panels])
    for s,q in np.ndindex(2,2):
        cell=f'{s}_{q}'
        base=np.array(complete[s,q,'fractional'])
        np.testing.assert_array_equal(gold[cell+'_two'][:,0],base)
        np.testing.assert_array_equal(gold[cell+'_lift'][:,0],complete[s,q,'lift'])
        arms={}
        for name in NAMES:
            a=np.array(complete[s,q,name]);d=a.astype(float)-base
            arms[name]=dict(all_groups=int(a.sum()),count_only=sum(counts[s,q,name]),fixed=int((a&~base).sum()),
                            lost=int((~a&base).sum()),gain=[d.mean(),*np.quantile(d[boot].mean(1),[.025,.975])])
        both_singles=np.array(complete[s,q,'missing_veto'])&np.array(complete[s,q,'spurious_veto'])
        out[cell]=dict(arms=arms,helped_by_either_correction_alone=int((both_singles&~base).sum()),
                       unrecovered_by_lift=int((~base&~np.array(complete[s,q,'lift'])).sum()))
    (root/'failure-trace.json').write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path)
    trace(p.parse_args().root)
