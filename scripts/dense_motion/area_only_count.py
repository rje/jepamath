"""Test an ordinary RGB foreground-area retrieval observer across independent layouts."""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
from dense_motion.passive_contact_data import fixed_film,settings,coatings
from dense_motion.localized_probes import read


def collect(root,panel,c):
    source=root.parent/f'contact-passive-{panel}';features=[];counts=[];keys=[]
    for rank in range(24 if panel==509 else 16):
        ident=panel*1000000+c*200000+rank*1000;n=3+(rank//4+c)%2
        rows=read(source/f'{ident}.pkl.gz')['rows'];pt=settings(c+101,rank,n,panel!=509);co=coatings(ident,c,rank,panel!=509)
        for q in (0,1):
            area=[]
            for t in (0,1):
                z=fixed_film(ident,c,rank,n,pt,co[q],sign=t)
                area.append((abs(z['movies'].astype(np.int16)-z['empty']).max(-1)>10).sum((-1,-2)))
            a,b=area;np.testing.assert_array_equal(a[:,0],b[:,0])
            x=np.column_stack((a[:,0],.5*(a[:,1:]+b[:,1:])-a[:,:1],abs(a[:,1:]-b[:,1:])))
            for w,value in enumerate(x):
                tr=rows[0,q,0,0,w]['tr']
                assert (tr>=0).all() and all(np.array_equal(tr,rows[0,q,t,d,w]['tr']) for t,d in np.ndindex(2,2))
                features.append(value);counts.append(len(set(tr)));keys.append((ident,n,q,w))
    np.savez_compressed(root/f'{panel}-{c}.npz',x=features,y=counts,key=keys)


def load(root,panel):
    files=[np.load(root/f'{panel}-{c}.npz') for c in range(4)]
    return [np.concatenate([z[k] for z in files]) for k in ('x','y','key')]


def assess(root):
    base,y,training=load(root,509);scale=base.std(0);scale[scale==0]=1
    ids=np.unique(training[:,0]);assert len(ids)==96
    values=np.arange(1,5);stats={}
    prior=np.mean([np.mean(y[training[:,0]==i,None]==values,axis=0) for i in ids],axis=0).argmax()+1
    for panel in (510,513):
        x,truth,key=load(root,panel);dist=cdist(x/scale,base/scale,'sqeuclidean');nearest=[];votes=[]
        for ident in ids:
            take=training[:,0]==ident;d=dist[:,take];best=d.min(1);tie=d==best[:,None]
            nearest.append(best);votes.append((tie.astype(float)@(y[take,None]==values))/tie.sum(1)[:,None])
        nearest=np.stack(nearest,1);votes=np.stack(votes,1);rank=np.argsort(nearest,axis=1,kind='stable')
        # In the event of a tie across the kth layout, share its weight among all tied layouts.
        for width in (0,1,5,21):
            if width:
                bound=np.take_along_axis(nearest,rank[:,width-1:width],axis=1)
                inside=nearest<bound;equal=nearest==bound
                weight=inside+equal*((width-inside.sum(1))/equal.sum(1))[:,None]
                pred=(weight[:,:,None]*votes).sum(1).argmax(1)+1
            else:pred=np.full(len(key),prior)
            for q in (0,1):
                sel=key[:,2]==q;layouts=np.unique(key[sel,0]);assert len(layouts)==64
                records=[]
                for i in layouts:
                    m=sel&(key[:,0]==i);correct=truth[m]==pred[m]
                    records.append([correct.all(),correct.mean(),key[m,1][0]])
                a=np.array(records);boot=np.random.default_rng(panel).integers(64,size=(10000,64))
                stats[f'{panel}_{q}_{width}']=dict(complete=int(a[:,0].sum()),per_world=[a[:,1].mean(),*np.quantile(a[boot,1].mean(1),[.025,.975])],
                    cap_strata={str(n):[int(a[a[:,2]==n,0].sum()),float(a[a[:,2]==n,1].mean())] for n in (3,4)})
    (root/'final.json').write_text(json.dumps(dict(training_layouts=len(ids),prior=int(prior),systems=stats),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--panel',type=int);p.add_argument('--cell',type=int)
    a=p.parse_args();a.root.mkdir(exist_ok=True)
    if a.cell is None:assess(a.root)
    else:collect(a.root,a.panel,a.cell)
