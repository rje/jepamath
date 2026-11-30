"""Independent 522M evaluation of wider supervision with motion-matched references."""
import argparse,json
from pathlib import Path
import numpy as np

from dense_motion.learn_directional_motion import features
from dense_motion.passive_contact_score import evaluate,load_reader
from dense_motion.passive_proposal_ceiling import outcome
from dense_motion.localized_probes import read


def assess(root,*,panel=522,source_prefix='removal',weights=None):
    home=root.parent
    weights=root/'results' if weights is None else weights
    names=('uniform','control','extra')
    nets={}
    for s in (0,1):
        nets[s,'uniform']=load_reader(home/'selected-contact-lessons/results'/f'{s}-mixed_vector-8000.pt')
        for a in ('control','extra'):nets[s,a]=load_reader(weights/f'{s}-{a}-8000.pt')
    values,systems={},{}
    for m in ('radial','lateral'):
        source=home/f'{source_prefix}-{panel}-{m}'
        dest=root/m;dest.mkdir(exist_ok=True)
        score,data,known,failed,iv=evaluate(source,nets,names,panel,dest,input_features=features)
        with np.load(dest/'layouts.npz') as z:
            order=np.argsort(z['ids']);current=z['ids'][order];sizes=z['cap_count'][order]
        if m=='radial':ids=current
        else:np.testing.assert_array_equal(ids,current)
        values[m]={k:np.array(v)[order,0] for k,v in data.items()}
        systems[m]=dict(verified=sum(known),failed=[p.stem for p in failed],scores=score)
    cap=np.zeros((64,2,2,2),bool);matched=0
    for i,ident in enumerate(ids):
        files=[home/f'{source_prefix}-{panel}-{m}'/f'{ident}.pkl.gz' for m in ('radial','lateral')]
        bank=[read(f) if f.exists() else None for f in files]
        if all(b is not None for b in bank):
            a,b=bank;assert a['starts']==b['starts'] and a['scale_choices']==b['scale_choices'] and a['rows'].keys()==b['rows'].keys()
            for k in a['pixels']:np.testing.assert_array_equal(a['pixels'][k],b['pixels'][k])
            for k,r in a['rows'].items():np.testing.assert_array_equal(r['tr'],b['rows'][k]['tr'])
            matched+=1
        for j,one in enumerate(bank):
            if one is None:continue
            cap[i,j]=True
            for (s,q,t,d,w),r in one['rows'].items():
                if cap[i,j,s,q]:cap[i,j,s,q]=(r['tr']>=0).all() and outcome(r)=='possible'
    qualifies=absolute=matched>=61 and min(v['verified'] for v in systems.values())>=61
    details={}
    for j,m in enumerate(('radial','lateral')):
        for s,q in np.ndindex(2,2):
            key=f'{s}_{q}'
            old,control,new=[values[m][key+'_'+a] for a in names]
            assert (np.maximum.reduce([old,control,new])<=cap[:,j,s,q]).all()
            a,b=iv(new-old),iv(new-control)
            details[f'{m}_{key}']=dict(complete=[int(v.sum()) for v in (old,control,new)],possible=int(cap[:,j,s,q].sum()),
                                       vs_uniform=a,vs_control=b,by_parts={str(n):[int(v[sizes==n].sum()) for v in (old,control,new)] for n in (3,4)})
            if q==1 and m=='lateral':qualifies &= min(a[0],b[0])>=6/64 and b[1]>0
            if (q==1 and m=='radial') or (q==0 and m=='lateral'):qualifies &= min(a[0],b[0])>=-3/64
            absolute &= new.sum()>=48
    return dict(results=systems,matched=matched,comparisons=details,qualifies=bool(qualifies),absolute=bool(absolute))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args()
    (a.root/'final.json').write_text(json.dumps(assess(a.root),indent=2)+'\n')
