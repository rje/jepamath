"""Test every identifiable three-call formula in a bounded grammar using frozen arithmetic."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from dense_motion.quantity_rule_exam import material
from dense_motion.quantity_sign_compare import logits
from dense_motion.quantity_sign_exam import compare_heads
from dense_motion.quantity_three_signs import frozen_operations

PROGRAMS=[(f,*stages) for depth in (1,2,3) for f in range(3)
          for stages in itertools.product(range(6),repeat=depth-1)]
PAIRS=list(itertools.product(range(1,6),repeat=2))
SHALLOW=21


def exact(p,a,b,limit=True):
    def ops(x,y,k):return (x+y,x-y,x*y)[k]
    v=ops(a,b,p[0]);ok=(v>=1)&(v<=10)
    for stage in p[1:]:
        v=ops(v,(a,b)[stage%2],stage//2)
        ok&=(v>=1)&(v<=10)
    return np.where(ok,v,-1) if limit else v


def design(home):
    root=home/'quantity-deep-rules'
    root.mkdir(exist_ok=True)
    a,b=np.array(PAIRS).T
    exacts=np.stack([exact(p,a,b) for p in PROGRAMS])
    x,y=np.array(list(itertools.product(range(1,10),repeat=2))).T
    groups={}
    for i,p in enumerate(PROGRAMS):
        groups.setdefault(tuple(exact(p,x,y,False)),[]).append(i)
    selected=[];excluded=[]
    for members in groups.values():
        def skip(reason):excluded.append(dict(programs=members,reason=reason))
        if min(members)<SHALLOW:
            skip('shallower algebraic equivalent')
            continue
        candidate=max(members,key=lambda i:int((exacts[i]>0).sum()))
        row=exacts[candidate]
        ix=np.flatnonzero(row>0).tolist()
        if len(ix)<5:
            skip('fewer than five admissible pairs')
            continue
        for support in itertools.combinations(ix,3):
            rest=sorted(set(ix)-set(support))
            tied=np.flatnonzero((exacts[:,support]==row[list(support)]).all(1))
            if tied.min()>=SHALLOW and np.all(exacts[tied][:,rest]==row[rest]):
                selected.append(dict(target=candidate,members=members,worked=list(support),query=rest,
                                     consistent=tied.tolist()))
                break
        else:skip('no identifying three-example set')
    d=dict(programs=PROGRAMS,pairs=PAIRS,classes=len(groups),selected=selected,excluded=excluded)
    (root/'design.json').write_text(json.dumps(d,indent=2))
    print('design',len(groups),len(selected),sum(len(v['query']) for v in selected),flush=True)
    return d,exacts


def predictions(calc,cal,a,b):
    prior={}
    out=[]
    for p in PROGRAMS:
        parent=p[:-1]
        if not parent:
            if parent not in prior:prior[parent]=calc(cal,a,b)
            val=prior[parent][:,p[0]]
        else:
            key=(parent,p[-1]%2)
            if key not in prior:
                old=prior[parent,'value']
                diff=abs(old[:,None]-cal)
                near=(diff==diff.min(1,keepdims=True))
                good=(near.sum(1)==1)&np.isfinite(old)
                selected=cal[np.arange(len(a)),near.argmax(1)]
                yy=(a,b)[p[-1]%2]
                pred=calc(cal,selected,yy)
                prior[key]=np.where(good[:,None],pred,np.nan)
            val=prior[key][:,p[-1]//2]
        value=np.where((val>=.5)&(val<=10.5),val,np.nan)
        prior[p,'value']=value
        out.append(value)
    return np.stack(out,-1)


@torch.inference_mode()
def run(home,bank, factory=frozen_operations, arm=None):
    root=home/'quantity-deep-rules'
    if bank==912 and not json.loads((home/'quantity-sign-910/deep.json').read_text())['qualified']:return
    spec=json.loads((root/'design.json').read_text())
    groups=spec['selected']
    ideal=np.stack([exact(p,*np.array(PAIRS).T) for p in PROGRAMS],axis=-1)
    assert groups
    dest,ids,decks=material(home,bank)
    cells=ids%1000000//10000
    rng=np.random.default_rng(bank)
    placement=np.array([[i,*[rng.choice(np.flatnonzero(cells==c)) for c in rng.permutation([n for n in range(4) if n!=cell])]] for i,cell in enumerate(cells)])
    all_rules=[];all_queries=[];traces=[]
    for s in (0,1):
        cal,left,right,out=[decks[ix,s] for ix in placement.T]
        visual=(cal>0).all(1)&(left>0).all(1)&(right>0).all(1)&(out>0).all(1)
        x,y=np.array(PAIRS).T
        pred=predictions(factory(home,s),np.repeat(cal,len(x),0),left[:,x-1].ravel(),right[:,y-1].ravel()).reshape(len(ids),len(x),-1)
        net=compare_heads(home/'quantity-sign-compare',s,'shared-risk')[0]
        rs=[];qs=[];seed_trace=[]
        for rule in groups:
            target=rule['target'];sup=rule['worked'];q=rule['query']
            endings=ideal[sup,target]
            def quality(expected):
                total=np.zeros((len(ids),len(PROGRAMS)))
                squared=np.zeros_like(total)
                for at,n in zip(sup,expected):
                    observed=out[:,n-1];v=pred[:,at]
                    stub=torch.tensor(np.stack([observed]*3,-1),dtype=torch.float32)
                    raw=logits(net,'shared-risk',stub,torch.tensor(v,dtype=torch.float32)).numpy()
                    total+=np.where(np.isfinite(v),raw,-np.inf)
                    squared-=np.where(np.isfinite(v),(v-observed[:,None])**2,np.inf)
                return total,squared
            cmp,err=quality(endings)
            shallow=cmp.copy();shallow[:,SHALLOW:]=-np.inf
            shuffled,_=quality(np.roll(endings,1))
            # Exact search is the ideal arithmetic reference. It uses the same three worked pairs.
            reference=np.broadcast_to((ideal[sup]==endings[:,None]).all(0),cmp.shape)
            methods=[cmp,shallow,err,None,None,shuffled]
            answers=ideal[q,target]
            gap=abs(pred[:,q,:,None]-out[:,None,None,:])
            nearest=(gap==gap.min(-1,keepdims=True)).astype(float)
            nearest/=np.maximum(1,nearest.sum(-1,keepdims=True))
            hit=(nearest*(np.arange(1,11)==answers[:,None])[None,:,None,:]).sum(-1)
            rule_results=[];query_results=[];picks=[]
            for i,m in enumerate(methods):
                if i==3:good=reference
                elif i==4:good=np.broadcast_to((np.arange(len(PROGRAMS))==target),cmp.shape)
                else:good=(m==m.max(-1,keepdims=True))&np.isfinite(m)
                weight=good/np.maximum(1,good.sum(-1,keepdims=True))
                success=hit if i!=3 else np.broadcast_to((ideal[q]==answers[:,None]),hit.shape)
                rule_results.append((success.prod(1)*weight).sum(-1)*visual)
                query_results.append(((success*weight[:,None]).sum(-1)*visual[:,None]).mean(1))
                picks.append(np.flatnonzero(good[0]).tolist())
            rs.append(np.stack(rule_results,-1));qs.append(np.stack(query_results,-1));seed_trace.append(picks)
        all_rules.append(rs);all_queries.append(qs);traces.append(seed_trace)
    h=np.array(all_rules);v=h.mean((1,2))
    pal=np.stack([h[:,:,cells==c].mean((1,2)) for c in range(4)],1)
    passed=bool(v[...,0].min()>=.75 and pal[:,[1,3],0].min()>=.75 and
                (v[:,0]-np.maximum(v[:,1],v[:,5])).min()>=.25)
    d=dict(qualified=passed,layouts=ids.tolist(),methods=['learned comparison','two calls maximum','squared error',
        'ideal integer search','given program / learned execution','shuffled endings'],complete=v.tolist(),by_camera=pal.tolist(),
        individual_queries=np.array(all_queries).mean((1,2)).tolist(),per_rule=h.mean(2).tolist(),picks_first_layout=traces)
    stem='deep' if arm is None else arm
    (dest/(stem+'.json')).write_text(json.dumps(d,indent=2))
    np.savez_compressed(dest/(stem+'.npz'),complete=h,query_mean=all_queries)
    print(bank,stem,passed,v.round(3),flush=True)
    return d


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path);p.add_argument('banks',type=int,nargs='*');args=p.parse_args()
    home=args.home.resolve()
    if not args.banks:design(home)
    for bank in args.banks:run(home,bank)
