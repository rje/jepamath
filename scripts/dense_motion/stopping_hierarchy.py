"""Candidate physical groupings along a fixed scored graph and a filmed pixel-removal teacher."""
import argparse,gzip,hashlib,pickle
from pathlib import Path
import numpy as np
import torch

from dense_motion.group_consistency import correct
from dense_motion.initial_scale_confirmation import multiscale
from dense_motion.learn_directional_motion import features
from dense_motion.localized_probes import read
from dense_motion.motion_evidence_held import changed_masks,locations,window
from dense_motion.passive_contact_data import coatings,fixed_film,networks,settings
from dense_motion.passive_contact_score import load_reader
from dense_motion.sideways_contact_transfer import render


def actions(image,removed,masks):
    gone=np.abs(image.astype(np.int16)-removed).max(-1)>10
    flags=(masks[:,None]&gone).sum((-1,-2))>=.5*masks.sum((-1,-2))[:,None]
    return np.where(flags.sum(1)==1,flags.argmax(1),-1)


def states(n,pairs,scores):
    owner=np.arange(n)
    groups=[owner.copy()]
    boundaries=[]
    for boundary in np.unique(scores)[::-1]:
        changed=False
        for a,b in pairs[scores==boundary]:
            left,right=owner[[a,b]]
            if left!=right:
                owner[owner==left]=right
                changed=True
        if changed:
            boundaries.append(boundary)
            groups.append(owner.copy())
    return groups,np.array(boundaries)


def describe(group,pairs,scores,upper,lower):
    n=len(group)
    sizes=np.unique(group,return_counts=True)[1]
    k=len(sizes)
    within=group[pairs[:,0]]==group[pairs[:,1]]
    # A query-local count-only baseline can distinguish prevalence by available region count.
    categories=np.zeros((6,6),np.float32)
    categories[min(n,5),min(k,5)]=1
    shape=[k/max(1,n),np.max(sizes,initial=0)/max(1,n),sum(sizes==1)/max(1,n),
           np.sum(sizes*(sizes-1))/max(n*(n-1),1),float(within.mean()) if len(pairs) else 0.]
    edge=np.tanh(scores/4)
    hi,lo=np.tanh(np.array([upper,lower])/4)
    inside=edge[within];out=edge[~within]
    movement=[hi,lo,hi-lo,float(edge[within].sum())/max(1,len(edge)),
              np.min(inside,initial=1.),np.max(out,initial=-1.),
              float(inside.mean()) if len(inside) else 0.,float(out.mean()) if len(out) else 0.]
    return np.r_[categories.ravel(),shape,movement].astype(np.float32)


def record(r,scores,act):
    pairs=r['pair']
    mapped=(act[pairs]>=0).all(1)
    np.testing.assert_array_equal(mapped,np.isfinite(r['y']))
    np.testing.assert_array_equal((act[pairs[:,0]]!=act[pairs[:,1]])[mapped],r['y'][mapped])
    groups,bounds=states(r['n'],pairs,scores)
    zero=int((bounds>0).sum())
    a,b=np.triu_indices(len(act),1)
    chosen=(act[a]>=0)&(act[b]>=0)
    expected=act[a[chosen]]==act[b[chosen]]
    x=[];cost=[];right=[];num=[]
    for j,g in enumerate(groups):
        upper=np.inf if j==0 else bounds[j-1]
        lower=-np.inf if j==len(bounds) else bounds[j]
        x.append(describe(g,pairs,scores,upper,lower))
        cost.append(int(((g[a[chosen]]==g[b[chosen]])!=expected).sum()))
        right.append(correct(r,g[pairs[:,0]]==g[pairs[:,1]]))
        num.append(len(np.unique(g)))
    assert right[zero]==correct(r,scores>0)
    return dict(x=np.stack(x),cost=np.array(cost),right=np.array(right),zero=zero,cut=bounds,
                region_pairs=len(expected),part_count=len(r['tr']),physical_count=len(set(r['tr'])),groups=np.array(num))


@torch.inference_mode()
def collect_one(home,panel,motion,cell,rank,nets,heads,teacher_prefix="stop-teacher"):
    source=home/f'stopping-{panel}-{motion}';dest=home/f'{teacher_prefix}-{panel}-{motion}'
    dest.mkdir(exist_ok=True)
    ident=panel*1000000+cell*200000+rank*1000;name=f'{ident}.pkl.gz'
    path=dest/name
    if path.exists() or path.with_name(f'{ident}.rejected').exists():return
    if not (source/name).exists():
        if (source/f'{ident}.rejected').exists():
            path.with_name(f'{ident}.rejected').write_text((source/f'{ident}.rejected').read_text())
            return
        raise FileNotFoundError(source/name)
    bank=read(source/name);num=3+(rank//4+cell)%2
    held=panel not in (511,512)
    paint=settings(101+cell,rank,num,held)
    fn=fixed_film if motion=='radial' else render
    rows={}
    for q,coat in enumerate(coatings(ident,cell,rank,held)):
        for t in (0,1):
            film=fn(ident,cell,rank,num,paint,coat,sign=t)
            movies=film['movies'];frames=movies.reshape(-1,128,128,3)
            assert hashlib.sha256(movies[0,0].tobytes()).hexdigest()==bank['starts'][q]
            keep=window(film);obs=torch.from_numpy(frames)
            for s,(marker,cut,_) in enumerate(nets):
                use=bank['scale_choices'][s,q][0]
                heat=multiscale(marker,obs) if use else marker(obs)[:,0].sigmoid().numpy()
                for w in range(len(movies)):
                    for d in (0,1):
                        ix=5*w+4*d;im=frames[ix]
                        regions=changed_masks(im,film['empty'],keep,locations(heat[ix],keep,'centroid',cut))
                        rem=film['end_departures' if d else 'departures'][w]
                        row=bank['rows'][s,q,t,d,w]
                        assert len(regions)==row['n']
                        assert (row['tr']>=0).all() and np.array_equal(row['tr'],bank['rows'][s,1-q,t,d,w]['tr'])
                        pred=heads[s](torch.from_numpy(features(row))).numpy()
                        rows[s,q,t,d,w]=record(row,pred,actions(im,rem,regions))
    assert rows.keys()==bank['rows'].keys()
    tmp=path.with_suffix('.tmp')
    with gzip.open(tmp,'wb') as f:pickle.dump(rows,f,protocol=5)
    tmp.replace(path)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path);p.add_argument('panel',type=int);p.add_argument('motion')
    p.add_argument('cell',type=int);p.add_argument('fold',type=int);p.add_argument('--wider',action='store_true');a=p.parse_args()
    ns=networks(a.home)
    weights='additional-removal-lessons/results' if a.wider else 'selected-contact-lessons/results'
    arm='extra' if a.wider else 'mixed_vector'
    heads=[load_reader(a.home/weights/f'{s}-{arm}-8000.pt') for s in (0,1)]
    prefix='stop-extra-teacher' if a.wider else 'stop-teacher'
    import time
    for rank in range(a.fold,24 if a.panel in (511,512) else 16,2):
        ident=a.panel*1000000+a.cell*200000+rank*1000;folder=a.home/f'stopping-{a.panel}-{a.motion}'
        while not any((folder/f'{ident}{suffix}').exists() for suffix in ('.pkl.gz','.rejected')):time.sleep(4)
        collect_one(a.home,a.panel,a.motion,a.cell,rank,ns,heads,prefix)
