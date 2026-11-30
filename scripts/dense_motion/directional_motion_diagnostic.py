"""Test which relative motion signals transfer when filmed edits supply correspondence."""
import argparse,json
from itertools import combinations
from pathlib import Path
import numpy as np
from dense_motion.localized_probes import read
from dense_motion.passive_contact_data import fixed_film,settings,coatings
from dense_motion.sideways_contact_transfer import render
from dense_motion.two_weak_probes import components


def measures(tracks,pairs):
    a,b=pairs.T
    vec=tracks[:,:,b]-tracks[:,:,a]   # turns, time, pair, two image axes
    initial=vec[0,0];norm=np.linalg.norm(initial,axis=-1)
    if (norm==0).any():raise ValueError('coincident observed centers')
    np.testing.assert_allclose(vec[1,0],initial)
    dist=np.linalg.norm(vec,axis=-1).mean(0)
    axial=abs(dist-norm).max(0)
    normal=initial[:,[1,0]]*[-1,1]/norm[:,None]
    transverse=abs(((vec.mean(0)-initial)*normal).sum(-1)).max(0)
    return np.stack((axial,transverse),1)


def collect(root,panel,arm,c):
    source=root.parent/f'contact-passive-{panel}'
    values=[];target=[];meta=[]
    for rank in range(24 if panel==509 else 16):
        ident=panel*1000000+c*200000+rank*1000;n=3+(rank//4+c)%2
        ref=source/f'{ident}.pkl.gz'
        lateral=root.parent/'sideways-515'/ref.name
        if not ref.exists() or (arm=='lateral' and not lateral.exists()):
            for f in ([ref,lateral] if arm=='lateral' else [ref]):assert f.exists() or f.with_suffix('').with_suffix('.rejected').exists()
            continue
        rows=read(lateral if arm=='lateral' else ref)['rows']
        yy,xx=np.indices((128,128));paint=settings(c+101,rank,n,panel!=509)
        for q,coat in enumerate(coatings(ident,c,rank,panel!=509)):
            films=[(render if arm=='lateral' else fixed_film)(ident,c,rank,n,paint,coat,sign=t) for t in (0,1)]
            regions=np.stack([z['track_masks'] for z in films]);area=regions.sum((-1,-2))
            if (area==0).any():continue
            centers=np.stack([(regions*axis).sum((-1,-2))/area for axis in (yy,xx)],axis=-1)
            pairs=np.array(list(combinations(range(n),2)))
            for w in range(centers.shape[1]):
                truth=rows[0,q,0,0,w]['tr']
                if (truth<0).any():continue
                v=measures(centers[:,w],pairs)
                target.extend(truth[pairs[:,0]]!=truth[pairs[:,1]])
                values.extend(v);meta.extend([(ident,q,w,n,a,b) for a,b in pairs])
    np.savez_compressed(root/f'{panel}-{arm}-{c}.npz',x=values,y=target,meta=meta)


def load(root,panel,arm):
    files=[np.load(root/f'{panel}-{arm}-{c}.npz') for c in range(4)]
    return [np.concatenate([f[k] for f in files]) for k in ('x','y','meta')]


def quantile(values,ids):
    keys,idx,count=np.unique(ids,return_inverse=True,return_counts=True)
    w=1/count[idx];order=np.argsort(values)
    return float(values[order][np.searchsorted(np.cumsum(w[order]),.95*len(keys))])


def learn(root):
    x,y,meta=load(root,509,'radial');ids=meta[~y,0];joined=x[~y]
    scale=np.array([quantile(joined[:,i],ids) for i in (0,1)]);assert np.all(scale>0)
    joint=quantile((joined/scale).max(1),ids)
    (root/'locked.json').write_text(json.dumps(dict(scale=scale.tolist(),joint=joint,layouts=len(set(ids)))))


def assess(root):
    z=json.loads((root/'locked.json').read_text());names=['distance','transverse','combined'];out={};delta={}
    boot=np.random.default_rng(515111).integers(64,size=(10000,64))
    for arm in ('radial','lateral'):
        x,y,meta=load(root,515,arm);u=x/z['scale'];split=np.column_stack((u>1,u.max(1)>z['joint']))
        for q in (0,1):
            scores=[];valid=0
            for c in range(4):
                for rank in range(16):
                    ident=515000000+c*200000+rank*1000;n=3+(rank//4+c)%2
                    sub=np.flatnonzero((meta[:,0]==ident)&(meta[:,1]==q));ok=np.ones(3,bool)
                    expected=2**(n-1)
                    if len(set(meta[sub,2]))!=expected:ok[:]=False
                    else:valid+=1
                    for w in range(expected):
                        ix=sub[meta[sub,2]==w]
                        if not len(ix):continue
                        pairs=meta[ix,4:];truth=components(n,pairs[~y[ix]])[1]
                        truth=truth[:,None]==truth
                        for j in range(3):
                            group=components(n,pairs[~split[ix,j]])[1]
                            ok[j]&=np.array_equal(group[:,None]==group,truth)
                    scores.append(ok)
            a=np.array(scores,int);keep=meta[:,1]==q
            for j,name in enumerate(names):
                out[f'{arm}_{q}_{name}']=dict(complete=int(a[:,j].sum()),retained=valid,
                    split_sensitivity=float(split[keep&y,j].mean()),false_split=float(split[keep&~y,j].mean()))
            d=a[:,2]-a[:,0];delta[f'{arm}_{q}']=[int(d.sum()),*np.quantile(d[boot].sum(1),[.025,.975]).tolist()]
    (root/'final.json').write_text(json.dumps(dict(systems=out,combined_minus_distance=delta),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--panel',type=int);p.add_argument('--arm');p.add_argument('--cell',type=int);p.add_argument('--lock',action='store_true');a=p.parse_args();a.root.mkdir(exist_ok=True)
    if a.lock:learn(a.root)
    elif a.cell is not None:collect(a.root,a.panel,a.arm,a.cell)
    else:assess(a.root)
