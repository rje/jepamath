"""Enumerate real affine arithmetic fits to four physical joins."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import sympy as sp
from dense_motion.quantity_balance_exam import score_code
from dense_motion.quantity_balance_films import joins


def compatible(x,y,z,w):
    design=np.column_stack([x@w,y@w,np.ones(len(x))])
    coef,_,rank,_=np.linalg.lstsq(design,z@w,rcond=1e-9)
    if abs(design@coef-z@w).max()>1e-7:return None
    return w,coef,int(rank)


def all_fits(pair,end):
    x,y=pair[:,0].astype(int),pair[:,1].astype(int);z=end.astype(int)
    coeff=np.zeros(4,dtype=int)
    for i,j,k in itertools.product(range(2),repeat=3):
        mat=np.column_stack([x[:,i],y[:,j],np.ones(len(x),int),z[:,k]])
        coeff[i+j+k]+=int(sp.Matrix(mat).det())
    if not coeff.any():return 'degenerate polynomial',[]
    t=sp.Symbol('t');poly=sp.Poly(sum(int(v)*t**i for i,v in enumerate(coeff)),t)
    directions=[]
    for root in set(poly.real_roots()):
        v=np.array([1.,float(root.evalf(30))]);directions.append(v/np.linalg.norm(v))
    if coeff[3]==0:directions.append(np.array([0.,1.]))
    fits=[r for w in directions if (r:=compatible(x,y,z,w)) is not None]
    label='unique' if len(fits)==1 and fits[0][2]==3 else 'multiple or deficient'
    return label,fits


def audit(home):
    with np.load(home/'quantity-four-joins/upload/joins.npz') as f:pair,end=f['small_pair'],f['small_combined']
    with np.load(home/'quantity-sign-982/balance-films.npz') as f:exam=dict(f)
    refs=np.roll(np.arange(24),6);rows=[];example=None
    for seed in (0,1):
        for i,(xy,z) in enumerate(zip(pair[:,:,seed],end[:,:,seed])):
            label,fits=all_fits(xy,z);models=[];choices=[]
            for w,coef,rank in fits:
                eq,joined=score_code(lambda x:x@w,coef,exam,seed,refs)
                models.append(dict(w=w.tolist(),coef=coef.tolist(),rank=rank,match=eq.mean(),join=joined.mean()))
                # Use a real deck and the actual two held operand readings for a witness.
                inputs=exam['pair'][0,:,seed];cards=exam['deck'][refs[0],:,seed]
                scores=((inputs@w)@coef[:2]+coef[2])[:,None]-cards@w
                at=np.abs(scores);unique=(at==at.min(1,keepdims=True)).sum(1)==1
                choices.append(np.where(unique,exam['deck_order'][refs[0],at.argmin(1)],-99))
            if len(choices)>1 and example is None:
                picks=np.array(choices)
                diff=np.flatnonzero((picks.min(0)!=picks.max(0))&(picks!=-99).all(0))
                if len(diff):
                    k=int(diff[0]);example=dict(panel=i,seed=seed,training_inputs=xy.tolist(),training_end=z.tolist(),
                        held_inputs=exam['pair'][0,k,seed].tolist(),held_effects=joins(10)[k],
                        true_end=int(exam['join_truth'][0,k]),choices=picks[:,k].tolist())
            rows.append(dict(reader=seed,panel=i,status=label,candidates=models))
    d=dict(rows=rows,example=example)
    (home/'quantity-four-joins/ambiguity.json').write_text(json.dumps(d,indent=2))
    from collections import Counter
    print(Counter(r['status'] for r in rows[:24]),example,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path);a=p.parse_args();audit(a.home.resolve())
