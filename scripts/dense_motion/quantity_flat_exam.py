"""Score an unseen display family with the existing card and worked-operation tests."""
import argparse
from itertools import permutations
import json
from pathlib import Path

import numpy as np
from dense_motion.quantity_worked_exam import examine


def read(home,bank):
    root=home/f'quantity-flat-{bank}';ad=json.loads((root/'admission.json').read_text())
    if not ad['qualified']:return None
    ids=np.array(ad['selected']);rows={k:[] for k in ('unit','area','groups')}
    for i in ids:
        with np.load(root/'values'/f'{i}.npz') as z:
            for k in rows:rows[k].append(z[k])
    return ids,*[np.array(rows[k]) for k in rows]


def decks(values,areas,ids,bank):
    rng=np.random.default_rng(bank);mem=[];area=[];order=[];cells=[]
    for i in range(0,len(ids),2):
        for rank in (0,1):
            lab=rng.permutation(7)
            mem.append(values[i:i+2,:,rank].mean(axis=(0,2))[np.argsort(lab)])
            area.append(areas[i:i+2,:,rank].mean(axis=(0,2))[np.argsort(lab)])
            order.append(lab);cells.append(ids[i]%1000000//10000)
    return np.array(mem),np.array(area),np.array(order),np.array(cells)


def run(home,bank):
    panel=read(home,bank)
    if panel is None:return
    ids,v,area,groups=panel
    mem,paint,order,cells=decks(v,area,ids,bank)
    directions=[(q,r) for q in range(7) for r in (q-1,q+1) if 0<=r<7]
    hits=[];hard=[];coverage=[]
    for t,ident in enumerate(ids):
        other=np.flatnonzero(cells!=(ident%1000000//10000))
        scores=[];hardrows=[[] for _ in directions]
        for k,frame in np.ndindex(2,2):
            value=v[t,:,k,frame]
            for o in other:
                options=mem[o][order[o]];sizes=paint[o][order[o]]
                d=abs(value[:,None]-options[None]);wins=d==d.min(axis=1,keepdims=True)
                scores.append(wins[np.arange(7),np.arange(7)]/wins.sum(axis=1))
                for idx,(q,r) in enumerate(directions):
                    source=area[t,q,k,frame]
                    if abs(source-sizes[r])<abs(source-sizes[q]):
                        delta=d[q,r]-d[q,q]
                        hardrows[idx].append((delta>0)+.5*(delta==0))
        hits.append(np.mean(scores,axis=0));coverage.append(list(map(len,hardrows)))
        hard.append([np.mean(a,axis=0) if a else [np.nan,np.nan] for a in hardrows])
    acc=np.mean(hits,axis=0);cov=(np.array(coverage)>0).sum(0);ah=np.nanmean(hard,axis=0)
    good=bool((acc>=.80).all() and (cov>=8).all() and (ah>=.75).all())
    expected=np.arange(2,9)[None,:,None,None,None]
    d=dict(qualified=good,layouts=len(ids),quantities=list(range(2,9)),accuracy=acc.tolist(),
           directions=(np.array(directions)+2).tolist(),area_disagreement=ah.tolist(),coverage=cov.tolist(),
           mean_detected_groups=groups.mean(axis=(0,2,3)).tolist(),mae=abs(v-expected).mean(axis=(0,2,3)).tolist())
    root=home/f'quantity-flat-{bank}'
    (root/'perception.json').write_text(json.dumps(d,indent=2)+'\n')
    print('perception',bank,good,acc.round(3).tolist(),'hard minimum',ah.min(axis=0),flush=True)
    if not good:return
    # Fix the first teaching pair for each palette/camera role; keep both independent sample ranks.
    quad=np.array([t for t in permutations(range(len(mem)),4) if len(set(cells[list(t)]))==4])
    ordered=mem[np.arange(len(mem))[:,None],order]
    roles=[ordered[quad[:,r]] for r in range(4)]
    examine(home,bank,data=(quad,roles),dest=root/'operation')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path);p.add_argument('bank',type=int,choices=[772,774])
    a=p.parse_args();run(a.home.resolve(),a.bank)
