"""Fit and evaluate native group membership from one chronological early-rotation clip."""
import argparse,gzip,hashlib,json,pickle
from pathlib import Path

import numpy as np
from dense_motion.constant_area_fit import train
from dense_motion.expected_motion_groups import ARMS,describe
LOCK='native-forecast-groups-lock.json'


def rotate(v, angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.stack((c*v[..., 0] - s*v[..., 1], s*v[..., 0] + c*v[..., 1]), axis=-1)


def integrated_residuals(x, tracks, ids):
    first, last = [p-p.mean(0) for p in tracks[[0, 2]]]
    angle = np.arctan2((first[:, 0]*last[:, 1] - first[:, 1]*last[:, 0]).sum(),
                       (first*last).sum())
    vec = tracks[:, ids[:, 0]] - tracks[:, ids[:, 1]]
    estimate = (rotate(vec[0], angle) + rotate(vec[1], .5*angle) + vec[2])/3
    unit = vec[2]/np.linalg.norm(vec[2], axis=1, keepdims=True)
    normal = unit[:, ::-1]*[-1, 1]
    for frame, col in ((3, 3), (4, 7)):
        residual = vec[frame] - rotate(estimate, (frame-2)*.5*angle)
        x[:, col] = (residual*unit).sum(1)
        x[:, col+1] = (residual*normal).sum(1)


def pair_features(positions,end,pairs,*,integrate=False,match_positions=None):
    from scipy.optimize import linear_sum_assignment
    width=len(positions[0]);query=positions[-1 if end else 0]
    if width<2 or any(len(p)!=width for p in positions):
        x=np.zeros((len(pairs),17),np.float32)
        x[:,0]=np.linalg.norm(query[pairs[:,0]]-query[pairs[:,1]],axis=-1)
        return x,x.copy()
    tracks=[positions[0]];perm=np.arange(width)
    matching=positions if match_positions is None else match_positions
    for t,v in enumerate(positions[1:],start=1):
        costs=((matching[t-1][perm][:,None]-matching[t][None,:])**2).sum(-1)
        _,perm=linear_sum_assignment(costs)
        tracks.append(v[perm])
    ids=np.argsort(perm)[pairs] if end else pairs
    result=describe(np.array(tracks)[None,None],ids)
    x,late=result[0][0,0],result[1][0,0]
    if integrate and len(ids):
        integrated_residuals(x,np.array(tracks),ids)
    x[:,-1]=1;late[:,-1]=1
    return x,late


def banks(root,panel):
    return root.parent/f'native-early-rotation-{panel}'


def rows_for(f):
    with gzip.open(f,'rb') as stream:blob=pickle.load(stream)
    rows=blob['rows']
    if any((r['tr']<0).any() or not np.array_equal(r['tr'],rows[s,1-q,t,d,w]['tr']) for (s,q,t,d,w),r in rows.items()):return None
    return rows


def prepare(root, *, source=banks, lock_name=LOCK):
    upload=root/'upload';upload.mkdir(exist_ok=True)
    blocks=[[],[]];tables=[[],[]];quality={};lock={};ok=True
    for p in (509,511):
        folder=source(root,p);files=sorted(folder.glob('*.pkl.gz'))
        assert len(files)+len(list(folder.glob('*.rejected')))==96
        verified=0
        for f in files:
            rows=rows_for(f)
            if rows is None:continue
            verified+=1;ident=int(f.name.split('.')[0])
            for s in (0,1):
                parts=[]
                for q,t,d in np.ndindex(2,2,2):
                    group=[]
                    for key,r in rows.items():
                        if key[:4]!=(s,q,t,d):continue
                        valid=np.isfinite(r['y'])
                        if not valid.any():continue
                        x,local=r['single_forecast']
                        group.append((x[valid],local[valid],1-r['y'][valid]))
                    if group:
                        x,local,y=map(np.concatenate,zip(*group))
                        shifted=np.random.default_rng([ident,s,q,t,d,550]).permutation(y)
                        parts.append((x,local,y,shifted))
                if parts:
                    packed=list(map(np.concatenate,zip(*parts)));blocks[s].append(packed);tables[s].append(len(packed[2]))
        quality[p]=verified;ok &= verified>=90
    stats={}
    for s,stack in enumerate(blocks):
        x,local,y,shift=map(np.concatenate,zip(*stack))
        assert np.isfinite(x).all() and np.isfinite(local).all() and np.isin(y,[0,1]).all()
        classes=np.bincount(y.astype(int),minlength=2)
        stats[s]=dict(classes=classes.tolist(),untracked=float((x[:,-1]==0).mean()),shifted_agreement=float((y==shift).mean()),layouts=len(stack))
        ok &= classes.min()>=1000 and (y!=shift).any()
        count=np.array(tables[s]);table=np.zeros((len(count),count.max()),int);start=0
        for i,n in enumerate(count):table[i,:n]=np.arange(start,start+n);start+=n
        f=upload/f'{s}-training.npz'
        np.savez_compressed(f,x=x,distance=local,y=y.astype('f'),shift=shift.astype('f'),table=table,count=count)
        lock[f.name]=hashlib.sha256(f.read_bytes()).hexdigest()
    if ok:Path(__file__).with_name(lock_name).write_text(json.dumps(lock,indent=2)+'\n')
    (root/'quality.json').write_text(json.dumps(dict(qualifies=bool(ok),verified=quality,systems=stats),indent=2)+'\n')


def evaluate(root,panel):
    import torch
    from dense_motion.constant_area_fit import PairReader
    from dense_motion.group_consistency import correct
    nets={}
    for s in (0,1):
        for name,_,_ in ARMS:
            h=PairReader();h.load_state_dict(torch.load(root/'results'/f'{s}-{name}.pt',weights_only=True,map_location='cpu'));nets[s,name]=h.eval()
    n=64 if panel==550 else 96;flags=np.zeros((n,2,2,3),bool);verified=0
    for i in range(n):
        cell,rank=divmod(i,n//4);ident=panel*1000000+cell*200000+rank*1000
        f=banks(root,panel)/f'{ident}.pkl.gz'
        if not f.exists():
            assert f.with_name(f'{ident}.rejected').exists()
            continue
        rows=rows_for(f)
        if rows is None:continue
        verified+=1;flags[i]=True
        with torch.inference_mode():
            for (s,q,t,d,w),r in rows.items():
                x,local=r['single_forecast']
                for a,(name,_,_) in enumerate(ARMS):
                    edge=nets[s,name](torch.from_numpy(local if name=='late' else x)).numpy()>0
                    flags[i,s,q,a]&=correct(r,edge)
    boot=np.random.default_rng(panel).integers(n,size=(10000,n));cmp={}
    for s,j in np.ndindex(2,2):
        diff=flags[:,s,1,0].astype(int)-flags[:,s,1,j+1];cmp[f'{s}_{j+1}']=[int(diff.sum()),*np.quantile(diff[boot].sum(1),[.025,.975]).tolist()]
    z=dict(verified=verified,axes=['seed','paint','reader'],order=[a for a,_,_ in ARMS],complete=flags.sum(0).tolist(),prominent_gains=cmp)
    if panel==550:z['qualifies']=bool(verified>=61 and np.all(flags[...,0].sum(0)>=48) and all(v[0]>=6 and v[1]>0 for v in cmp.values()))
    (root/f'{panel}.json').write_text(json.dumps(z,indent=2)+'\n');np.savez_compressed(root/f'{panel}-layouts.npz',complete=flags)
    return flags.sum(0)[:,1]


def screen(root):
    counts=np.stack([evaluate(root,n) for n in (509,511)])
    gain=counts[:,:,0,None]-counts[:,:,1:]
    gate=bool(np.all(counts[:,:,0]>=48) and np.all(gain>=0) and np.all(gain.mean(0)>=6))
    (root/'training.json').write_text(json.dumps(dict(qualifies=gate,prominent=counts.tolist(),gains=gain.tolist()),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('prepare','train','screen','fresh'));p.add_argument('root',type=Path);p.add_argument('out',nargs='?',type=Path);a=p.parse_args()
    if a.mode=='train':train(a.root,a.out,lock=LOCK,arms=ARMS,steps=8000,training_file='{seed}-training.npz')
    elif a.mode=='prepare':prepare(a.root)
    elif a.mode=='screen':screen(a.root)
    else:
        assert json.loads((a.root/'training.json').read_text())['qualifies']
        evaluate(a.root,550)
