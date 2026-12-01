"""Index the disjoint worked examples that can demonstrate a teacher-labelled intervention."""
import argparse
import json
from pathlib import Path
import numpy as np


def prepare(root):
    home=root.parent
    records=json.loads((home/'quantity-successor-reduced/admission.json').read_text())['ids']
    ids=np.repeat(np.asarray(records),2,axis=0)
    cells=ids[:,0]%1000000//10000
    assert np.all(cells==ids[:,1]%1000000//10000)
    with np.load(home/'quantity-successor-student/upload/student.npz') as z:
        matches=z['matches'];truth=z['labels']
    before,after=cells[matches].T
    pools={}
    sizes=[]
    for a in range(4):
        for b in range(4):
            if a==b:continue
            allowed=(before!=a)&(before!=b)&(after!=a)&(after!=b)&(before!=after)
            indices=np.flatnonzero(allowed)
            pool=matches[indices]
            assert len(pool)>0
            assert len(np.intersect1d(ids[pool].ravel(),ids[(cells==a)|(cells==b)].ravel()))==0
            assert set(np.unique(cells[pool]))==set(range(4))-{a,b}
            pools[f'{a}_{b}']=indices
            sizes.append(len(pool))
    assert np.all(before!=after) and len(set(sizes))==1
    actual=np.arange(1,3)[None,:,None,None]+np.arange(-1,2)[None,None,:,None]
    root.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(root/'demo-pools.npz',cells=cells,**pools)
    data=dict(qualified=True,labels_from='Frozen physical teacher',source_layouts=len(np.unique(ids)),
              query_answer_pairs=len(matches),demo_pairs_per_camera_pair=sizes,
              agreement_by_start_action_seed=(truth==actual).mean(0).tolist())
    (root/'preflight.json').write_text(json.dumps(data,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path)
    prepare(p.parse_args().root.resolve())
