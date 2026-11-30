"""Distinguish counting a number from recovering the particular physical groups behind it."""
import argparse,json
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
import torch
from dense_motion.learn_directional_motion import frozen_readers,features
from dense_motion.localized_probes import read
from dense_motion.two_weak_probes import components
from dense_motion.connector_coat_data import label_graph


@torch.inference_mode()
def assess(root,panel,regime,*,source=None,models=None,arms=('calibrated','mixed_vector')):
    if source is None:source=root.parent/f'passive-directions-{panel}-{regime}'
    if models is None:
        lesson=root.parent/'directional-lesson-517';models=frozen_readers(lesson,lesson/'results')
    bins=defaultdict(list);conf=defaultdict(Counter);layout_complete=Counter();verified=0
    for cell,rank in np.ndindex(4,16):
        ident=panel*1000000+cell*200000+rank*1000;n=3+(rank//4+cell)%2
        file=source/f'{ident}.pkl.gz';within=defaultdict(list);seen=True
        if file.is_file():
            rows=read(file)['rows']
            for (s,q,t,d,w),r in rows.items():
                tr=r['tr'];reference=(tr>=0).all() and np.array_equal(tr,rows[s,1-q,t,d,w]['tr'])
                if not reference:seen=False;continue
                k=len(set(tr));x=torch.from_numpy(features(r))
                for arm in arms:
                    edges=models[s,arm](x).numpy()>0
                    count=components(r['n'],r['pair'][edges])[0]
                    right=int(count==k);group=right and label_graph(r['n'],r['pair'],edges,r['anchor'],r['ov'],r['area'],tr)
                    key=(s,q,n,k,arm)
                    within[key].append([count<k,right,count>k,group])
                    conf[key][int(count)]+=1
        else:
            assert (source/f'{ident}.rejected').exists()
            seen=False
        verified+=seen
        for s,q in np.ndindex(2,2):
            for arm in arms:
                all_ok=True
                for k in range(1,n+1):
                    key=(s,q,n,k,arm);v=np.asarray(within[key],float).reshape(-1,4)
                    means=v.mean(0).tolist() if len(v) else [None]*4
                    count_all=bool(seen and len(v) and v[:,1].all());group_all=bool(seen and len(v) and v[:,3].all())
                    bins[key].append((means,count_all,group_all));all_ok&=group_all
                layout_complete[f'{s}_{q}_{arm}']+=all_ok
    results={}
    for key,rows in bins.items():
        valid=[v for v,_,_ in rows if v[0] is not None]
        stats=np.array(valid,float);res=dict(layouts=len(rows),available=len(valid),count_all=sum(a for _,a,_ in rows),group_all=sum(b for _,_,b in rows),predicted_counts=conf[key])
        assert len(rows)==32
        if len(stats):
            np.testing.assert_allclose(stats[:,:3].sum(1),1)
            boot=np.random.default_rng(panel).integers(len(stats),size=(4000,len(stats)))
            for i,nm in enumerate(('under','right','over','group')):
                a=stats[:,i];res[nm]=[a.mean(),*np.quantile(a[boot].mean(1),[.025,.975]).tolist()]
        results['_'.join(map(str,key))]=res
    root.mkdir(exist_ok=True)
    (root/f'{panel}-{regime}.json').write_text(json.dumps(dict(verified=verified,complete=layout_complete,results=results),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('panel',type=int);p.add_argument('regime');a=p.parse_args();assess(a.root,a.panel,a.regime)
