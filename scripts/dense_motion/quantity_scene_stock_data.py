"""Build a training-only montage of verified empty-start tabletop insertion paths."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from dense_motion.quantity_real_insert_source import read


def groups(manifest,split):
    setups={}
    for row in manifest:
        if row['split']!=split:continue
        domain,location,view,*suffix=row['group'].split('/')
        key='/'.join([domain,location,*suffix])
        setups.setdefault(key,{})[view]=row['frames']
    assert all(set(views)=={'top','bottom'} for views in setups.values())
    return setups


def pack(data,out):
    m=json.loads((out/'verified-table-files.json').read_text())
    scenes=[]
    for views in groups(m,'train').values():
        scenes.append([[read(data/name) for name in views[v]] for v in ('top','bottom')])
    arr=np.array(scenes);assert arr.shape==(7,2,11,96,128,3)
    upload=out/'upload';upload.mkdir(exist_ok=True)
    dest=upload/'teaching.npz';np.savez_compressed(dest,scenes=arr)
    checks=json.loads((out/'verified-table-origin-checks.json').read_text())
    assert len(checks)==66 and all(v['additional_labels']==list(range(11)) for v in checks)
    pre=dict(qualified=True,train_layouts=7,pairs=140,development_layouts=len(groups(m,'validation')),
             reserved_layouts=len(groups(m,'test')),sha256=hashlib.sha256(dest.read_bytes()).hexdigest())
    (out/'preflight.json').write_text(json.dumps(pre,indent=2));print(pre)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('data',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();pack(a.data,a.out)
