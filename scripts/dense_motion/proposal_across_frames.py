"""Upper bounds on recovering unresolved physical groups from another endpoint."""
import argparse,json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from dense_motion.local_data_scaling import PANELS
from dense_motion.local_data_scaling_ceiling import inspect
from dense_motion.neighbor_context import MOTIONS


def evaluate(root):
    reference=root.parent/'local-data-scaling'
    panels=(*PANELS,512)
    order=['every_view','either_end_each_turn','any_view','first_endpoint','last_endpoint']
    gains=[]
    with ProcessPoolExecutor(6) as pool:
        tasks={(p,m):pool.submit(inspect,root,p,m,by_view=True) for p in panels for m in (0,1)}
        for p in panels:
            v=np.stack([tasks[p,m].result() for m in (0,1)],1)
            with np.load(reference/f'{p}-ceiling.npz') as archive:np.testing.assert_array_equal(v[...,0],archive['possible'])
            assert np.all(v[...,0]<=v[...,1]) and np.all(v[...,1]<=v[...,2])
            np.savez_compressed(root/f'{p}-layouts.npz',views=v)
            (root/f'{p}.json').write_text(json.dumps(dict(panel=p,movements=MOTIONS,order=order,axes=['movement','seed','paint','view_rule'],
                                                           complete=v.sum(0).tolist()),indent=2)+'\n')
            gains.append(v[:,1,:,1,1].astype(int)-v[:,1,:,1,0])
    rng=np.random.default_rng(540)
    samples=np.stack([v[rng.integers(96,size=(10000,96))].sum(1) for v in gains[:-1]]).mean(0)
    train=np.stack([v.sum(0) for v in gains[:-1]])
    bounds=np.quantile(samples,[.025,.975],axis=0)
    held=gains[-1].sum(0)
    rule=dict(training_gains=train.tolist(),means=train.mean(0).tolist(),intervals=bounds.T.tolist(),validation_gain=held.tolist(),
              training_qualifies=bool(np.all(train.mean(0)>=6) and np.all(bounds[0]>0)),validation_support=bool(np.all(held>=6)))
    (root/'summary.json').write_text(json.dumps(rule,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();evaluate(a.root)
