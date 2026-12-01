"""Test which invariant is selected on the same two-channel visual input."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import itertools
import json
from pathlib import Path
import numpy as np
import torch
from dense_motion.quantity_balance_exam import correctness,score_code
from dense_motion.quantity_balance_films import BalanceScene,joins,make
from dense_motion.quantity_balance_fit import encoder,code
from dense_motion.quantity_two_worlds import WORLDS


def transfer_board(args):
    home,bank,c,k=args;torch.set_num_threads(1)
    scene=BalanceScene(home,bank,c,k,k%2==1)
    grid=list(itertools.product(range(11),repeat=2))
    starts=[scene.stocks(a,b) for a,b in grid]
    beginning=[];end=[];truth=[];samples={}
    for (a,b),(l,r) in zip(grid,starts):
        frame=scene.frame((l,r))
        beginning.append(scene.read(frame,(l,r)))
        clip=[np.concatenate(frame,axis=1)] if k==0 and (a,b)==(2,5) else []
        free=scene.rng.permutation([v for v in range(1,11) if v not in l]).tolist()
        while r and free:
            r.pop();l.append(free.pop());frame=scene.frame((l,r))
            if len(clip):clip.append(np.concatenate(frame,axis=1))
        end.append(scene.read(frame,(l,r)));truth.append(len(l)+len(r))
        if len(clip):samples['transfer']=np.stack(clip)
    order=scene.rng.permutation(21);deck=[]
    for val in order:
        state=scene.stocks(min(val,10),max(val-10,0))
        deck.append(scene.read(scene.frame(state),state))
    if samples:np.savez_compressed(home/f'quantity-sign-{bank}'/f'{c}-transfer.npz',**samples)
    return dict(start=beginning,end=end,truth=truth,deck=deck,order=order,read=scene.good/scene.total)


def stage(home,bank):
    folder=home/f'quantity-sign-{bank}';a=folder/'balance-films.npz';b=folder/'transfer-films.npz'
    if not a.exists():make(home,bank,False)
    if not b.exists():
        with ProcessPoolExecutor(4) as pool:r=list(pool.map(transfer_board,[(home,bank,c,k) for c in range(4) for k in range(6)]))
        np.savez_compressed(b,**{q:np.array([i[q] for i in r]) for q in r[0]})
    with np.load(a) as f:z=dict(f)
    with np.load(b) as f:t=dict(f)
    assert np.array_equal(z['start'],t['start'])
    return z,t


@torch.inference_mode()
def exam(home,bank):
    if bank==964 and not json.loads((home/'quantity-sign-962/laws.json').read_text())['qualified']:return
    z,t=stage(home,bank);folder=home/f'quantity-sign-{bank}'
    cells=np.repeat(np.arange(4),6);rng=np.random.default_rng(bank)
    ix=np.array([rng.choice(np.flatnonzero(cells!=c)) for c in cells])
    a,b=np.array(list(itertools.product(range(11),repeat=2))).T
    u,v=np.array(joins(10)).T
    assert np.all(t['truth']==a+b)
    all_rows=[];angles=[];scores={}
    primary=True
    for s in (0,1):
        rows=[];axes=[]
        for arm in WORLDS:
            chk=torch.load(home/'quantity-two-worlds/results'/f'{s}-{arm}.pt',map_location='cpu',weights_only=True)
            net=encoder(arm).eval();net.load_state_dict(chk['net'])
            def transform(x):return code(net,torch.tensor(x,dtype=torch.float32)).numpy()
            eq,added=score_code(transform,chk['coef'].numpy(),z,s,ix)
            totals=correctness(transform(t['start'][:,:,s]),transform(t['deck'][ix,:,s]),t['order'][ix],t['truth'])
            axis=net.weight.detach().numpy().flatten();axes.append(axis)
            row=dict(world=arm,weights=axis.tolist(),composition=chk['coef'].tolist(),equivalence=eq.mean(),
                 positive=eq[:,a-b>5].mean(),negative=eq[:,b-a>5].mean(),equal=eq[:,(a==b)&(a>0)].mean(),
                 joins=added.mean(),opposites=added[:,(u+v==0)&(u!=0)].mean(),new_joins=added[:,(abs(u)>3)|(abs(v)>3)|(abs(u+v)>3)].mean(),
                 total=totals.mean(),large_total=totals[:,a+b>10].mean(),whole_signed=(eq.all(1)&added.all(1)).mean(),
                 whole_total=totals.all(1).mean())
            rows.append(row)
            scores[f'{s}-{arm}-equivalence']=eq;scores[f'{s}-{arm}-joins']=added;scores[f'{s}-{arm}-total']=totals
        p,q,n=rows
        cos=abs(axes[0]@axes[1]/(np.linalg.norm(axes[0])*np.linalg.norm(axes[1])))
        primary &= min(p[k] for k in ('equivalence','positive','negative','equal','joins','opposites','new_joins'))>=.95
        primary &= min(q['total'],q['large_total'])>=.95 and min(q['whole_total'],p['whole_signed'])>=.75
        primary &= min(p['whole_signed']-q['whole_signed'],q['whole_total']-p['whole_total'])>=.25
        primary &= ((p['whole_signed']-n['whole_signed'])+(q['whole_total']-n['whole_total']))/2>=.25 and cos<=.1
        all_rows.append(rows);angles.append(float(cos))
    d=dict(qualified=bool(primary),rows=all_rows,axis_cosine=angles,layouts=24,equivalence=121,joins=len(u),
           physical_read=[z['read'].mean(0).tolist(),t['read'].mean(0).tolist()])
    (folder/'laws.json').write_text(json.dumps(d,indent=2));np.savez_compressed(folder/'laws.npz',**scores)
    print(bank,primary,angles,[[(r['whole_signed'],r['whole_total']) for r in rs] for rs in all_rows],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path);p.add_argument('banks',type=int,nargs='+');p.add_argument('--stage',action='store_true');args=p.parse_args()
    for bank in args.banks:
        if args.stage:stage(args.home.resolve(),bank)
        else:exam(args.home.resolve(),bank)
