"""Select a balanced, equal-sized broader physical curriculum from the same source layouts."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from dense_motion.quantity_operator_fit import read_stocks


def prepare(root):
    home=root.parent
    targets,layout,starts=read_stocks(home/'quantity-operator-train')
    base=home/'quantity-physical-operator/upload/operator.npz'
    picks=[];balance=np.zeros((4,3,2),int)
    for ident in np.unique(layout):
        cell=(ident%1000000)//10000
        k=ident%10000
        for n in range(3):
            ix=np.flatnonzero((layout==ident)&(starts==2+n))
            assert len(ix)==2
            lead=(k//3+n+k%3)%2
            ranks=(0,1) if k%3==n else (lead,)
            for r in ranks:
                picks.append(ix[r]);balance[cell,n,r]+=1
    assert np.all(balance==16) and len(picks)==384
    with np.load(base) as z:
        np.testing.assert_array_equal(z['targets'],targets[starts<4])
        np.testing.assert_array_equal(z['layouts'],layout[starts<4])
        events=z['events'];ids=z['event_ids']
    out=root/'upload'
    out.mkdir(parents=True,exist_ok=True)
    file=out/'operator.npz'
    np.savez_compressed(file,targets=targets[picks],events=events,layouts=layout[picks],event_ids=ids)
    lock=hashlib.sha256(file.read_bytes()).hexdigest()
    Path(__file__).with_name('quantity-curriculum-lock.json').write_text(json.dumps({'operator.npz':lock})+'\n')
    (root/'preflight.json').write_text(json.dumps(dict(qualified=True,per_camera_count_rank=balance.tolist(),layouts=len(np.unique(layout)),stocks=len(picks),events=len(ids),source_bank=700,sha256=lock),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path)
    prepare(p.parse_args().root.resolve())
