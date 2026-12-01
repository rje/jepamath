"""Evaluate a free signed coordinate on unseen magnitudes and physically composed balances."""
import argparse
import itertools
import json
from pathlib import Path
import numpy as np
import torch
from dense_motion.quantity_balance_fit import ARMS,encoder,code
from dense_motion.quantity_balance_films import joins,make


def correctness(p,cards,order,truth):
    dist=abs(p[:,:,None]-cards[:,None,:]);near=dist==dist.min(2,keepdims=True)
    guess=np.take_along_axis(order,near.argmax(2),1)
    return (near.sum(2)==1)&(guess==truth)


def score_code(transform,coef,z,seed,reference_index):
    index=np.arange(len(reference_index));decks=z['deck'][reference_index,:,seed];order=z['deck_order'][reference_index]
    neutral=transform(decks[index,np.argmin(abs(order),axis=1)])
    codes=transform(decks)-neutral[:,None]
    a=transform(z['start'][:,:,seed])-neutral[:,None]
    terms=transform(z['pair'][:,:,seed])-neutral[:,None,None]
    p=terms@coef[:2]+coef[2]
    return correctness(a,codes,order,z['truth']),correctness(p,codes,order,z['join_truth'])


def projection_null(home,z,seed,indices):
    with np.load(home/'quantity-balance/upload/conservation.npz') as data:
        pairs,ends,zero=[data[n][:,:,seed] for n in ('pair','combined')]+[data['origin'][:,seed]]
    summary=[]
    for angle in (np.arange(180)+.5)*np.pi/180:
        axis=np.array([np.cos(angle),np.sin(angle)])
        inp=(pairs-zero[:,None,None,:])@axis
        target=(ends-zero[:,None,:])@axis
        design=np.concatenate((inp,np.ones_like(inp[:,:,:1])),axis=2)
        coef=np.linalg.lstsq(design.reshape(-1,3),target.ravel(),rcond=None)[0]
        h,k=score_code(lambda xy:xy@axis,coef,z,seed,indices)
        summary.append((h.all(1)&k.all(1)).mean())
    return dict(angles=180,median=float(np.median(summary)),fraction_passing=float(np.mean(np.asarray(summary)>=.75)),
                mean=float(np.mean(summary)))


@torch.inference_mode()
def exam(home,bank):
    if bank==954 and not json.loads((home/'quantity-sign-952/balance.json').read_text())['qualified']:return
    folder=home/f'quantity-sign-{bank}';path=folder/'balance-films.npz'
    if not path.exists():make(home,bank,False)
    with np.load(path) as file:z=dict(file)
    cells=np.repeat(np.arange(4),6);rng=np.random.default_rng(bank)
    ix=np.array([rng.choice(np.flatnonzero(cells!=c)) for c in cells])
    xy=np.array(list(itertools.product(range(11),repeat=2)));truth=xy[:,0]-xy[:,1]
    ab=np.array(joins(10));a,b=ab.T;total=a+b
    assert np.all(z['truth']==truth) and np.all(z['join_truth']==total)
    masks={
        'equivalence all':np.ones(len(xy),bool),'unseen positive':truth>3,'unseen negative':truth< -3,
        'nonempty equality':(truth==0)&(xy[:,0]>0)}
    join_masks={'joined all':np.ones(len(a),bool),'unseen join':(abs(a)>3)|(abs(b)>3)|(abs(total)>3),
        'opposites to empty':(a!=0)&(total==0),'opposite signs':a*b<0,'same nonzero sign':a*b>0}
    rows=[];null=[];outputs={}
    for s in (0,1):
        seed_rows=[]
        for arm in ARMS:
            checkpoint=torch.load(home/'quantity-balance/results'/f'{s}-{arm}.pt',map_location='cpu',weights_only=True)
            net=encoder(arm).eval();net.load_state_dict(checkpoint['net'])
            def transform(array):return code(net,torch.tensor(array,dtype=torch.float32)).numpy()
            h,k=score_code(transform,checkpoint['coef'].numpy(),z,s,ix)
            row={tag:h[:,m].mean() for tag,m in masks.items()}
            row.update({tag:k[:,m].mean() for tag,m in join_masks.items()})
            complete=h.all(1)&k.all(1);row.update(arm=arm,complete=complete.mean(),per_camera=[complete[cells==c].mean() for c in range(4)])
            if arm!='nonlinear':
                weights=net.weight.detach().numpy().flatten()
                row['relative_common_shift']=float(abs(weights.sum())/max(abs(weights).max(),1e-8))
            outputs[f'{s}-{arm}-matches']=h
            outputs[f'{s}-{arm}-joins']=k
            seed_rows.append(row)
        rows.append(seed_rows);null.append(projection_null(home,z,s,ix))
    qualified=all(min(rs[0][k] for k in (*masks,*join_masks))>=.95 and rs[0]['complete']>=.75 and
                  rs[0]['complete']-max(rs[2]['complete'],rs[3]['complete'])>=.25 for rs in rows)
    d=dict(qualified=qualified,methods=ARMS,rows=rows,null_angles=null,physical_accuracy=z['read'].mean(0).tolist(),
           equivalence_queries=len(xy),join_queries=len(ab),held=4,layouts=len(cells))
    (folder/'balance.json').write_text(json.dumps(d,indent=2));np.savez_compressed(folder/'balance-scores.npz',**outputs)
    print(bank,qualified,[[(r['arm'],round(r['equivalence all'],3),round(r['joined all'],3),r['complete']) for r in rs] for rs in rows],null,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path);p.add_argument('banks',type=int,nargs='+');args=p.parse_args()
    for bank in args.banks:exam(args.home.resolve(),bank)
