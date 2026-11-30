"""Trace a frozen grouping score on exactly matched ordinary part pairs."""
import argparse,json
from collections import defaultdict
from itertools import permutations
from pathlib import Path
import numpy as np
import torch
from dense_motion.learn_directional_motion import features
from dense_motion.passive_contact_score import load_reader
from dense_motion.localized_probes import read

BLOCK=np.ones(239,int)
BLOCK[:96]=0;BLOCK[113:209]=0;BLOCK[227:]=2
ORDERS=tuple(permutations(range(3)))


def pairs(rows,s,q):
    grouped=defaultdict(lambda:[[],[]])
    for (seed,coat,t,d,w),r in rows.items():
        if (seed,coat)!=(s,q):continue
        x=features(r);assert x.shape[1]==len(BLOCK)
        names=np.sort(r['start'],axis=1);tr=r['tr']
        for j in np.flatnonzero(r['known']):
            a,b=names[j]
            if a<0 or a==b or ((names==names[j]).all(1)).sum()!=1:continue
            end=r['pair'][j][np.argsort(r['start'][j])]
            caps=[np.flatnonzero(r['anchor']==v) for v in end]
            if any(len(idx)!=1 for idx in caps):continue
            u,v=(int(z[0]) for z in caps)
            if u==v or min(tr[u],tr[v])<0:continue
            separate=bool(tr[u]!=tr[v])
            if separate!=bool(r['target'][j]):continue
            full=x[j,226]==1 and (x[j,-4:]==1).all()
            grouped[t,d,a,b,u,v][int(separate)].append((w,x[j],full))
    joined=[];split=[];full=[]
    for left,right in grouped.values():
        for w,a,fa in left:
            for v,b,fb in right:
                assert w!=v
                joined.append(a);split.append(b);full.append(fa and fb)
    return np.asarray(joined),np.asarray(split),np.array(full,bool)


@torch.inference_mode()
def contributions(net,a,b):
    if not len(a):return np.empty((0,5))
    p=[]
    for mask in range(8):
        inputs=np.where(((mask>>BLOCK)&1).astype(bool)[None,:],a,b)
        p.append(net(torch.from_numpy(inputs)).sigmoid().numpy().astype(float))
    np.testing.assert_array_equal(p[0],net(torch.from_numpy(b)).sigmoid().numpy())
    np.testing.assert_array_equal(p[7],net(torch.from_numpy(a)).sigmoid().numpy())
    diff=p[7]-p[0];part=np.zeros((len(a),3))
    for order in ORDERS:
        bits=0
        for index in order:
            nxt=bits|(1<<index);part[:,index]+=(p[nxt]-p[bits])/6;bits=nxt
    np.testing.assert_allclose(part.sum(1),diff,atol=1e-7)
    return np.column_stack((diff,(diff>0)+.5*(diff==0),part))


def assess(root,panel,regime):
    home=root.parent;folder=home/f'passive-directions-{panel}-{regime}'
    models=[load_reader(home/'directional-lesson-517/results'/f'{s}-mixed_vector-8000.pt') for s in (0,1)]
    bins=defaultdict(list);ids={}
    for c,rank in np.ndindex(4,16):
        ident=panel*1000000+c*200000+rank*1000;file=folder/f'{ident}.pkl.gz'
        if not file.is_file():
            assert (folder/f'{ident}.rejected').is_file();continue
        rows=read(file)['rows']
        for s,q in np.ndindex(2,2):
            a,b,full=pairs(rows,s,q);obs=contributions(models[s],a,b)
            for name,use in [('full',full),('all',np.ones(len(full),bool))]:
                k=f'{s}_{q}_{name}'
                if use.any():
                    bins[k].append([len(obs[use]),*obs[use].mean(0)]);ids.setdefault(k,[]).append(ident)
    stats={}
    for k,vals in bins.items():
        vals=np.array(vals);n=len(vals);boot=np.random.default_rng(panel).integers(n,size=(5000,n))
        st=dict(layouts=n,comparisons=int(vals[:,0].sum()))
        for j,label in enumerate(('total','discrimination','patch','distance','transverse'),1):
            v=vals[:,j];st[label]=[v.mean(),*np.quantile(v[boot].mean(1),[.025,.975]).tolist()]
        stats[k]=st
    root.mkdir(exist_ok=True)
    np.savez_compressed(root/f'{panel}-{regime}.npz',**{k:np.column_stack((ids[k],bins[k])) for k in bins})
    (root/f'{panel}-{regime}.json').write_text(json.dumps(stats,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('panel',type=int);p.add_argument('regime');a=p.parse_args();assess(a.root,a.panel,a.regime)
