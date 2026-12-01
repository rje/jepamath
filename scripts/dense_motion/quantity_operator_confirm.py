"""Open the independent stock and physical event banks after the learned update qualifies."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import subprocess
import sys

import numpy as np
from paired_emptying.film import make, Reject
from dense_motion.quantity_event_features import encode
from dense_motion.quantity_operator_score import evaluate


def film(args):
    dest,cell,k=args;n=3+2*(k%2)
    ident=704000000+10000*cell+k
    p=dest/'films'/f'{ident}.npz';bad=p.with_suffix('.rejected')
    if p.exists() or bad.exists():return
    try:data,_=make(ident,cell,n)
    except Reject as exc:bad.write_text(str(exc));return
    tmp=p.with_suffix('.tmp.npz');np.savez_compressed(tmp,**data);tmp.replace(p)


def run(root):
    home=root.parent
    assert json.loads((root/'development/scores.json').read_text())['qualified']
    event=home/'quantity-operator-confirm-events';stocks=home/'quantity-operator-confirm-stocks'
    (event/'films').mkdir(parents=True,exist_ok=True);(event/'events').mkdir(exist_ok=True)
    with ProcessPoolExecutor(8) as pool:list(pool.map(film,[(event,c,k) for c,k in np.ndindex(4,64)]))
    paths=sorted((event/'films').glob('*.npz'));bad={p.stem:p.read_text() for p in (event/'films').glob('*.rejected')}
    assert len(paths)+len(bad)==256
    cells=np.zeros((4,2),int)
    for p in paths:cells[(int(p.stem)%1000000)//10000,int(p.stem)%2]+=1
    good=bool(cells.min()>=4 and cells.sum(0).min()>=32)
    (event/'admission.json').write_text(json.dumps(dict(adequate=good,by_cell=cells.tolist(),rejected=bad),indent=2)+'\n')
    if not good:return
    for module,args in [('quantity_operator_stocks',[stocks,706,16]),('quantity_operator_targets',[stocks])]:
        subprocess.run([sys.executable,'-m','dense_motion.'+module,*map(str,args)],check=True)
    if not json.loads((stocks/'retrieval.json').read_text())['qualified']:return
    with ProcessPoolExecutor(4) as pool:list(pool.map(encode,[(event,p,3+2*(int(p.stem)%2)) for p in paths]))
    evaluate(root,stocks,event,root/'independent')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);run(p.parse_args().root.resolve())
