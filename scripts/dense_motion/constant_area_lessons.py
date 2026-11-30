"""Prepare filmed co-departure lessons and unlabelled relative-motion measurements."""
import argparse,hashlib,itertools,json
from pathlib import Path
import numpy as np
from dense_motion.constant_movie_area import InvalidMovie,layout
from dense_motion.three_cap_assembly import Reject

LOCK='constant-area-lessons-lock.json'


def describe(tracks,pairs):
    vec=tracks[:,:,:,pairs[:,0]]-tracks[:,:,:,pairs[:,1]]  # turn,world,time,pair,xy
    return describe_vectors(vec)


def describe_vectors(vec):
    start=vec[0,0,0];length=np.linalg.norm(start,axis=-1)
    unit=start/length[:,None];normal=unit[:,::-1]*np.array([-1.,1.])
    delta=vec[:,:,1:]-vec[:,:,:1]
    par=(delta*unit).sum(-1);trans=(delta*normal).sum(-1)
    distance=np.linalg.norm(vec[:,:,1:],axis=-1)-np.linalg.norm(vec[:,:,:1],axis=-1)
    def pack(a,b):
        by_t=np.stack((a.mean(0),b.mean(0),abs(a[0]-a[1]),abs(b[0]-b[1])),-1)
        arr=by_t.transpose(0,2,1,3).reshape(len(by_t),len(start),16)
        return np.concatenate((np.broadcast_to(length[None,:,None],(*arr.shape[:2],1)),arr),axis=2).astype(np.float32)
    return pack(par,trans),pack(distance,np.zeros_like(distance)),np.abs(trans.mean(0)).max(1)


def collect(root,panel,cell):
    count=24 if panel in (509,511) else 16
    bank=root/f'films-{panel}';bank.mkdir(exist_ok=True)
    for rank in range(count):
        ident=panel*1000000+cell*200000+rank*1000;path=bank/f'{ident}.npz'
        if path.exists() or path.with_suffix('.rejected').exists():continue
        try:stats,tracks,truth,start=layout(root.parent,panel,cell,rank,observations=True)
        except (InvalidMovie,Reject) as e:path.with_suffix('.rejected').write_text(str(e));continue
        pairs=np.array(list(itertools.combinations(range(truth.shape[1]),2)))
        x,dist,score=describe(tracks,pairs)
        y=truth[:,pairs[:,0]]==truth[:,pairs[:,1]]
        assert x.shape==dist.shape and x.shape[:2]==score.shape==y.shape
        ablations={}
        if panel==534:
            for t in (0,1):
                v,ds,sc=describe(np.repeat(tracks[t:t+1],2,axis=0),pairs)
                ablations.update({f'x{t}':v,f'distance{t}':ds,f'score{t}':sc})
        np.savez_compressed(path,x=x,distance=dist,score=score,y=y,ref=truth,pairs=pairs,start=start,frames=stats['frames'],swaps=stats['swapped_frames'],**ablations)


def prepare(root):
    upload=root/'upload';upload.mkdir(exist_ok=True);blocks=[];sets=[];ids=[];coverage={};shifts=[]
    for panel in (509,511):
        folder=root/f'films-{panel}';files=sorted(folder.glob('*.npz'))
        assert len(files)+len(list(folder.glob('*.rejected')))==96
        digest=set();frames=swaps=0
        for path in files:
            ident=int(path.stem)
            with np.load(path) as d:
                x,dist,score,y=[d[k] for k in ('x','distance','score','y')]
                digest.add(str(d['start']));frames+=int(d['frames']);swaps+=int(d['swaps'])
            w,p=y.shape;yr=y.copy()
            for i in range(p):
                shift=np.random.default_rng([ident,i,534]).integers(1,w)
                yr[:,i]=np.roll(y[:,i],shift)
            shifts.append((y==yr).mean())
            blocks.append((x.reshape(-1,17),dist.reshape(-1,17),score.ravel(),y.ravel(),yr.ravel()));ids.extend([ident]*(w*p))
        assert len(digest)==len(files)
        sets.append(digest);coverage[panel]=dict(verified=len(files),track_swaps=swaps,frames=frames)
    assert not sets[0]&sets[1]
    x,dist,score,y,shift=map(np.concatenate,zip(*blocks));labels=np.bincount(y.astype(int),minlength=2)
    assert np.isfinite(x).all() and np.isfinite(dist).all() and np.isfinite(score).all()
    ids=np.array(ids);unique,count=np.unique(ids,return_counts=True)
    table=np.zeros((len(unique),max(count)),int);weights=np.zeros(len(ids))
    for j,ident in enumerate(unique):
        idx=np.flatnonzero(ids==ident);table[j,:len(idx)]=idx;weights[idx]=1/len(idx)/len(unique)
    grid=np.arange(241)/20
    accuracy=(((score[:,None]<=grid)==y[:,None])*weights[:,None]).sum(0)
    threshold=float(grid[np.flatnonzero(accuracy>=accuracy.max()-1e-12)[0]])
    q=dict(panels=coverage,classes=labels.tolist(),threshold=threshold,threshold_training_pair_accuracy=float(accuracy.max()),
           shifted_label_agreement=float(np.mean(shifts)),qualifies=bool(min(v['verified'] for v in coverage.values())>=90 and labels.min()>1000))
    if q['qualifies']:
        path=upload/'training.npz';np.savez_compressed(path,x=x,distance=dist,y=y.astype(np.float32),shift=shift.astype(np.float32),table=table,count=count)
        Path(__file__).with_name(LOCK).write_text(json.dumps({path.name:hashlib.sha256(path.read_bytes()).hexdigest()},indent=2)+'\n')
    (root/'quality.json').write_text(json.dumps(q,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--panel',type=int,choices=(509,511,534,536));p.add_argument('--cell',type=int);a=p.parse_args()
    if a.panel is None:prepare(a.root)
    else:collect(a.root,a.panel,a.cell)
