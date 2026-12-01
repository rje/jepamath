"""Export only snapshots, empty references and RGB-decoded sets to the training machine."""
from concurrent.futures import ProcessPoolExecutor
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from dense_motion.quantity_pulse_movies import backgrounds
from dense_motion.quantity_removal_movies import movie,decode


def example(task):
    seed,k=task
    clip,bg,ids,order=movie(np.random.default_rng(seed),_BACKGROUNDS,k)
    pts,_=decode(clip,bg)
    target=np.zeros((24,32),bool)
    for y,x in pts:target[y,x]=1
    return clip[0],bg,target,ids


def initialize(package):
    global _BACKGROUNDS
    _BACKGROUNDS=backgrounds(package)


def pack(package,out):
    if not json.loads((out/'removal.json').read_text())['qualified']:raise RuntimeError('Source failed')
    upload=out/'upload';upload.mkdir(exist_ok=True)
    for offset,n,name in ((739134,352,'train'),(938321,88,'test')):
        with ProcessPoolExecutor(6,initializer=initialize,initargs=(package,)) as pool:
            data=list(pool.map(example,[(offset+i,i%11) for i in range(n)],chunksize=4))
        image,empty,points,masks=map(np.stack,zip(*data))
        if name=='test':
            np.savez_compressed(out/'rendered-test.npz',images=image,empty=empty,ids=masks)
        else:
            rng=np.random.default_rng(42771);perm=np.arange(n)
            counts=points.sum((1,2))
            for k in np.unique(counts):
                group=rng.permutation(np.flatnonzero(counts==k));assert len(group)>1
                perm[group]=np.roll(group,1)
            assert (perm!=np.arange(n)).all() and (counts[perm]==counts).all()
            path=upload/'removal.npz'
            np.savez_compressed(path,images=image,empty=empty,points=points,control=perm)
            sha=hashlib.sha256(path.read_bytes()).hexdigest()
            print(n,sha,flush=True)
            (out/'preflight.json').write_text(json.dumps(dict(qualified=True,sha256=sha,training=n,rendered_test=88,
                                                            decoded_counts=np.bincount(counts.astype(int)).tolist()),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('package',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
    pack(a.package,a.out)
