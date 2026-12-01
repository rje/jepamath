"""Can the existing grouped movie reader see the endpoints of a real single departure?"""
import argparse,json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
from scipy.ndimage import label
from paired_emptying.film import make,Reject
from dense_motion.shared_ownership_predict import predict


def film(args):
    root,cell,k=args
    n=4+k%2
    ident=696000000+10000*cell+k;p=root/'films'/f'{ident}.npz';bad=p.with_suffix('.rejected')
    if p.exists() or bad.exists():return
    try:data,_=make(ident,cell,n)
    except Reject as e:bad.write_text(str(e));return
    tmp=p.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,**data,n=n);tmp.replace(p)


def score(args):
    root,p,*reference=args;torch.set_num_threads(1)
    with np.load(p) as z:
        start,end=z['endpoints'][:2]
        sample=np.rint(np.linspace(start,end,5)).astype(int)
        clip=z['frames'][sample];empty=z['empty'];keep=z['box'].repeat(8,0).repeat(8,1)&~z['hopper'];n=int(reference[0] if reference else z['n'])
    fg=[]
    for frame in clip[[0,4]]:
        ids,_=label((abs(frame.astype('i2')-empty).max(-1)>10)&keep,np.ones((3,3)))
        fg.append(int((np.bincount(ids.ravel())[1:]>=3).sum()))
    assert fg==[n,n-1]
    guesses=np.empty((2,2,2),int)
    for rev,s in np.ndindex(2,2):
        movie=clip[::-1].copy() if rev else clip
        answers=predict(root.parent/'shared-ownership',movie,empty,keep,s)
        guesses[rev,s]=[a['count'] for a in answers]
    return dict(layout=int(p.stem),size=n,frames=sample.tolist(),foreground=fg,guesses=guesses.tolist())


def run(root):
    root=root.resolve();(root/'films').mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(8) as pool:
        list(pool.map(film,[(root,c,k) for c,k in np.ndindex(4,8)]))
    files=sorted((root/'films').glob('*.npz'));bad={p.stem:p.read_text() for p in (root/'films').glob('*.rejected')}
    assert len(files)+len(bad)==32
    cells=np.zeros((4,2),int)
    for p in files:cells[(int(p.stem)%1000000)//10000,int(p.stem)%2]+=1
    ok=len(files)>=24 and cells.min()>=3
    result=dict(attempted=32,admitted=len(files),by_cell_count=cells.tolist(),rejected=bad,adequate=bool(ok))
    if ok:
        with ProcessPoolExecutor(8) as pool:
            rows=list(pool.map(score,[(root,p) for p in files]))
        by={}
        for n in (4,5):
            a=np.array([r['guesses'] for r in rows if r['size']==n])
            truth=np.array([[n,n-1],[n-1,n]])[:,None,:]
            by[str(n)]=dict(layouts=len(a),both=(a==truth).all(-1).sum(0).tolist(),change=(np.diff(a,axis=-1)==np.diff(truth,axis=-1)).all(-1).sum(0).tolist())
        result.update(by_count=by,qualified=all((np.array(v['both'])>=.8*v['layouts']).all() for v in by.values()))
        (root/'choices.json').write_text(json.dumps(rows,indent=2)+'\n')
    (root/'results.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path)
    run(p.parse_args().root)
