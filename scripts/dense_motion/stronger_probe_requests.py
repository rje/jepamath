"""Assess when observable disagreement could justify a second, stronger filmed intervention."""
import argparse,json
from pathlib import Path
import numpy as np
from dense_motion.connector_coat_score import bounds


def arrange(home,panel):
    if panel==499:
        root=home/'rotation-nudge-499'
        a=np.concatenate([np.load(root/f'{c}-{f}.npz')['rows'] for c,f in np.ndindex(4,2)])
        # id, seed, coat, strength, direction, world, reader, count, truth, exact membership
        return a[a[:,6]==1][:,[0,7,4,5,8,9,10,11,12,13]]
    a=np.load(home/'gap-variation-500/rows.npz')['rows']
    a=a[a[:,2]>0][:,[0,1,3,2,4,5,6,7,8,9]]
    a[:,3]-=1
    return a


def read_worlds(a,s,q):
    b=a[(a[:,1]==s)&(a[:,2]==q)]
    ids=np.unique(b[:,0]);assert len(ids)==64
    worlds=[];strata=[]
    for i,ident in enumerate(ids):
        v=b[b[:,0]==ident]
        n=len(np.unique(v[:,5]));assert n in (4,8)
        c=(ident%1000000)//200000
        for w in range(n):
            z=v[v[:,5]==w]
            system=[]
            for strength,reader in ((0,1),(1,1),(0,2)):
                x=z[(z[:,3]==strength)&(z[:,6]==reader)];x=x[np.argsort(x[:,4])]
                np.testing.assert_array_equal(x[:,4],[0,1])
                system.append(x)
            weak,full,learned=system
            for m in (full,learned):np.testing.assert_array_equal(weak[:,8],m[:,8])
            ok=lambda x: bool(np.all((x[:,7]==x[:,8])&(x[:,9]==1)))
            back=weak[0,7]!=weak[1,7]
            worlds.append((i,ok(weak),ok(full),back,back or np.any(weak[:,7]!=learned[:,7])))
            strata.append((int(c),n))
    return np.array(worlds,int),np.array(strata)


def summarize(root):
    stats={};gates={};raw={}
    for panel in (499,500):
        data=arrange(root.parent,panel)
        boot=np.random.default_rng(1800+panel).integers(64,size=(10000,64))
        for s,q in np.ndindex(2,2):
            a,strata=read_worlds(data,s,q);i=a[:,0];w,f=a[:,1:3].astype(bool).T
            starts=np.r_[0,np.flatnonzero(np.diff(i))+1]
            comp=lambda good: np.logical_and.reduceat(good,starts,axis=-1)
            full=comp(f)
            k=f'{panel}_{s}_{q}'
            stats[k]=dict(worlds=len(w),repaired=int((~w&f).sum()),broken=int((w&~f).sum()),never=int((~w&~f).sum()),weak_layouts=int(comp(w).sum()),
                          full_layouts=int(full.sum()),oracle_layouts=int(comp(w|f).sum()),weak_world=float(w.mean()),full_world=float(f.mean()))
            for column,name in ((3,'playback'),(4,'readers')):
                req=a[:,column].astype(bool);out=np.where(req,f,w);actual=comp(out).astype(float)
                rng=np.random.default_rng(panel*100+s*10+q+column)
                # Each row is an independent random selection with exactly the observed request allocation in every stratum.
                rand=np.zeros((2000,len(w)),bool)
                for category in np.unique(strata,axis=0):
                    ix=np.flatnonzero((strata==category).all(1));take=int(req[ix].sum())
                    if take:
                        shuffled=np.argsort(rng.random((len(rand),len(ix))),axis=1)[:,:take]
                        rand[np.arange(len(rand))[:,None],ix[shuffled]]=True
                matched=comp(np.where(rand,f,w)).mean(0)
                stats[k][name]=dict(request=float(req.mean()),requests=int(req.sum()),fixed_requested=int((req&~w&f).sum()),
                   world=float(out.mean()),joint=bounds(actual,boot),against_full=bounds(actual-full,boot),against_random=bounds(actual-matched,boot),random=float(matched.mean()))
                raw[k+'_'+name]=actual
        for s in (0,1):
            for name in ('playback','readers'):
                cells=[stats[f'{panel}_{s}_{q}'][name] for q in (0,1)]
                gates[f'{panel}_{s}_{name}']=bool(all(v['request']<=.5 and v['against_full'][0]>=-.05 for v in cells) and np.mean([v['against_random'][0] for v in cells])>0)
    np.savez_compressed(root/'layouts.npz',**raw)
    (root/'final.json').write_text(json.dumps(dict(systems=stats,gates=gates),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);summarize(p.parse_args().root)
