"""Build training-only signed event targets from RGB and the known physical insertion schedule."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from dense_motion.quantity_real_vote_set_source import patch


def build(home):
    work=home/'quantity-signed-frames'
    audit=json.loads((home/'quantity-region-votes/temporal-source.json').read_text())
    if not audit['qualified']:raise ValueError('Source failed')
    rgb=home/'quantity-local-real-stock/upload/real-localized.npz'
    with np.load(rgb) as f:scenes=f['scenes']
    points=np.array(json.loads(Path(__file__).with_name('real-vote-targets.json').read_text())['points'])[:,:,:,0]
    records=[];marks=[]
    for g in range(19):
        for v in (0,1):
            for d in (1,2):
                for k in range(11-d):
                    target=points[g,v,k:k+d]
                    if d==2:
                        mid=scenes[g,v,k+1].astype('i2');after=scenes[g,v,k+2].astype('i2')
                        y,x=target[0]*4;shift=np.median(after-mid,axis=(0,1))
                        if abs(patch(after,y,x)-patch(mid,y,x)-shift).mean()>8 or abs(target[0]-target[1]).max()<=1:continue
                    records.append([g,v,k,d]);mask=np.zeros((24,32),bool)
                    mask[tuple(target.T)]=True;marks.append(mask)
    records=np.array(records);marks=np.stack(marks)
    rng=np.random.default_rng(41017);other=np.arange(len(marks))
    for v in (0,1):
        for d in (1,2):
            group=rng.permutation(np.where((records[:,1]==v)&(records[:,3]==d))[0]);other[group]=np.roll(group,1)
    assert (other!=np.arange(len(other))).all() and (marks.sum((1,2))==records[:,3]).all()
    assert np.bincount(records[:,3]).tolist()==[0,380,276]
    upload=work/'upload';upload.mkdir(exist_ok=True,parents=True);p=upload/'signed-frames.npz'
    np.savez_compressed(p,scenes=scenes,records=records,points=marks,other=other)
    sha=hashlib.sha256(p.read_bytes()).hexdigest()
    (work/'preflight.json').write_text(json.dumps(dict(qualified=True,sha256=sha,single=380,double=276),indent=2));print(sha)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path);a=p.parse_args();build(a.home)
