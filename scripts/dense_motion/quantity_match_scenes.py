"""Film fresh query and candidate stocks before constructing area-controlled choices."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse,json
import numpy as np
from resize_lesson.render import build,Reject


def stage(args):
    root,base,cell,rank=args
    ident=base*1000000+cell*10000+rank
    out=root/f'{ident}.npz'
    if out.exists() or out.with_suffix('.rejected').exists():return
    try:
        data,meta,movies=build(ident,cell,True,stock_counts=(2,2,3,3,4,4,5,5))
    except Reject as exc:
        out.with_suffix('.rejected').write_text(str(exc));return
    tmp=out.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,clips=np.asarray(movies)[:,:,::4],areas=meta['areas'],empty=data['empty'],keep=data['box'].repeat(8,0).repeat(8,1)&~data['hopper'])
    tmp.replace(out)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('base',type=int);p.add_argument('per_cell',type=int);a=p.parse_args()
    root=a.root.resolve()/'films';root.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(8) as pool:list(pool.map(stage,[(root,a.base,c,r) for c in range(4) for r in range(a.per_cell)]))
    pp=sorted(root.glob('*.npz'));bad={p.name:p.read_text() for p in root.glob('*.rejected')}
    assert len(pp)+len(bad)==4*a.per_cell
    (root.parent/'sources.json').write_text(json.dumps(dict(attempted=4*a.per_cell,prepared=len(pp),excluded=bad),indent=2)+'\n')
