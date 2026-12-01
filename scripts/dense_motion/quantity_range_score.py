"""Separate sign grounding, physical area disagreement and transfer of the frozen update."""
import argparse
import json
from pathlib import Path

import numpy as np

from dense_motion.quantity_card_binding import credit
from dense_motion.quantity_operator_sign import evaluate_lessons


def load_panel(root):
    check=json.loads((root/'admission.json').read_text())
    if not check['qualified']:
        return
    ids=np.asarray(check['selected'])
    cells=(ids%1000000)//10000
    per_cell=np.bincount(cells,minlength=4)
    assert len(per_cell)==4 and (per_cell==per_cell[0]).all() and per_cell[0]>=4 and per_cell[0]%2==0
    cols=[[],[],[]]
    for i in ids:
        with np.load(root/'features'/f'{i}.npz') as z:
            for out,key in zip(cols,('emb','counts','area'),strict=True):
                out.append(z[key])
    return ids,*map(np.stack,cols)


def score(root,bank,include_operator=True,lowest=4):
    data=load_panel(root)
    if data is None:
        return
    ids,features,groups,areas=data
    rng=np.random.default_rng(bank)
    mem=[];mem_area=[];labels=[];cells=[];mem_count=[]
    for i in range(0,len(ids),2):
        for rank in (0,1):
            sel=np.arange(rank,8,2)
            cards=rng.permutation(4)
            mem.append(features[i:i+2,sel,0].mean(0)[np.argsort(cards)])
            mem_area.append(areas[i:i+2,sel,0].mean(0)[np.argsort(cards)])
            mem_count.append(groups[i:i+2,sel,0].mean(0)[np.argsort(cards)])
            cells.append((ids[i]%1000000)//10000);labels.append(cards)
    mem,mem_area,mem_count,labels,cells=map(np.asarray,(mem,mem_area,mem_count,labels,cells))
    truth=np.arange(4)
    # The card positions in every output lesson reflect its own arbitrary permutation.
    rates={name:[] for name in ('sign','stock','tally','area')}
    sources=[]
    hard=[[[] for _ in range(4)] for _ in ids]
    directions=((1,2),(2,1),(2,3),(3,2))
    for i,ident in enumerate(ids):
        other=cells!=((ident%1000000)//10000)
        cards=labels[other]
        index=np.arange(len(cards))
        proto=mem[other]
        memo=mem_area[other]
        log={name:[] for name in rates}
        for rank in (0,1):
            stock=features[i,rank::2,1]
            area=areas[i,rank::2,1]
            tally=groups[i,rank::2,1]
            # Each input lesson occurs once across its two distinct teaching layouts.
            lesson=(i//2)*2+rank
            q=mem[lesson,labels[lesson]]
            for name,dist in [('sign',((q[:,None,None]-proto)**2).sum(-1)),
                              ('stock',((stock[:,None,None]-proto)**2).sum(-1)),
                              ('tally',abs(tally[:,None,None]-mem_count[other])),
                              ('area',abs(area[:,None,None,None]-memo[None,:,:,None]))]:
                ans=credit(dist,2)
                log[name].append(ans[truth[:,None],index,cards.T].mean(1))
            d=((stock[:,None,None]-proto)**2).sum(-1)
            for j,(real,foil) in enumerate(directions):
                target,wrong=cards[:,real],cards[:,foil]
                disagree=abs(area[real]-memo[index,wrong])<abs(area[real]-memo[index,target])
                delta=d[real,index,wrong]-d[real,index,target]
                hit=(delta>0)+.5*(delta==0)
                hard[i][j].extend(hit[disagree].tolist())
        for name in rates:
            rates[name].append(np.mean(log[name],axis=0))
        sources.append((groups[i]==(lowest+np.arange(8)//2)[:,None,None]).reshape(4,2,2,2).mean((1,2)))
    by={k:np.array(v) for k,v in rates.items()}
    avg={k:v.mean(0) for k,v in by.items()}
    # Equal weight per contributing query layout for each area-disagreement contrast.
    hc=np.array([[len(x) for x in row] for row in hard])
    per=np.array([[np.mean(x,axis=0) if x else [np.nan,np.nan] for x in row] for row in hard])
    hp=np.nanmean(per,axis=0)
    checks=dict(sign=bool(avg['sign'].min()>=.75),stock=bool(avg['stock'].min()>=.75),
                area_disagreement=bool((hp>=.75).all()),area_coverage=bool(((hc>0).sum(0)>=8).all()))
    result=dict(qualified=all(checks.values()),checks=checks,
                quantity_axes=f'quantity {lowest} through {lowest+3}, seed (area has one column)',rates={k:v.tolist() for k,v in avg.items()},
                exact_group_count=np.mean(sources,axis=0).tolist(),directions=(lowest+np.array(directions)).tolist(),
                area_disagreement=hp.tolist(),area_query_layouts=(hc>0).sum(0).tolist(),query_layouts=len(ids))
    (root/'perception.json').write_text(json.dumps(result,indent=2)+'\n')
    np.savez_compressed(root/'layout-scores.npz',ids=ids,**by,hard=per,hard_n=hc)
    if result['qualified'] and include_operator:
        out=root/'operator'
        out.mkdir(exist_ok=True)
        evaluate_lessons(root.parent,(mem,labels,None,cells),bank,out,lowest=lowest)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('bank',type=int)
    p.add_argument('--perception-only',action='store_true')
    args=p.parse_args()
    score(args.root.resolve(),args.bank,not args.perception_only)
