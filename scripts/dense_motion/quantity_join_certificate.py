"""Check when observed physical joins uniquely specify the scalar arithmetic up to scale."""
import argparse
import json
from pathlib import Path

import numpy as np
from dense_motion.quantity_balance_exam import score_code


def certify(matrix,fixed):
    x=matrix[:,2:4];y=matrix[:,4:6];z=matrix[:,:2]
    if fixed:
        w=np.array([1.,-1.])
    else:
        if np.linalg.matrix_rank(matrix)!=6:return None
        theta=np.linalg.svd(matrix,full_matrices=True)[2][-1];w=theta[:2]
        if np.linalg.norm(w)<1e-7:return None
        if any(abs(w[0]*t[1]-w[1]*t[0])>1e-7 for t in (theta[2:4],theta[4:6])):return None
    design=np.column_stack([x@w,y@w,np.ones(len(x))])
    if np.linalg.matrix_rank(design)!=3:return None
    coef=np.linalg.lstsq(design,z@w,rcond=None)[0]
    if abs(design@coef-z@w).max()>1e-7:return None
    return w,coef


def audit(home):
    with np.load(home/'quantity-two-worlds/upload/laws.npz') as f:pair=f['pair'];end=f['combined']
    with np.load(home/'quantity-sign-976/balance-films.npz') as f:exam=dict(f)
    rng=np.random.default_rng(976070);ref=np.roll(np.arange(24),6)
    rows={}
    for dose in (3,4,5,6,8,12):
        count=np.zeros((2,2),int);recovered=np.zeros_like(count)
        cache={}
        for _ in range(2048):
            boards=rng.choice(len(pair),dose,replace=False);j=rng.integers(pair.shape[1],size=dose)
            for seed in range(2):
                xy=pair[boards,j,seed];z=end[boards,j,seed]
                matrix=np.column_stack([z,xy[:,0],xy[:,1],np.ones(dose)])
                for method in range(2):
                    certified=certify(matrix,method==1)
                    if certified is None:continue
                    count[seed,method]+=1;w,coef=certified
                    # Common scalar scale cancels in equivalence and nearest-answer decisions.
                    coef=coef.copy();coef[2]/=w[0];w=w/w[0]
                    key=(seed,*np.round(w,8),*np.round(coef,8))
                    if key not in cache:
                        equiv,joins=score_code(lambda v:v@w,coef,exam,seed,ref)
                        cache[key]=min(equiv.mean(),joins.mean())>=.95
                    recovered[seed,method]+=cache[key]
        rows[str(dose)]=dict(certified=count.tolist(),held_recovery=recovered.tolist())
    d=dict(panels=2048,axes='seed,unknown balance / fixed balance',rows=rows)
    (home/'quantity-teaching-order/certificates.json').write_text(json.dumps(d,indent=2))
    print(d,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path);a=p.parse_args();audit(a.home.resolve())
