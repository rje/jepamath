"""Read separately filmed stages of procedures with identical worked endpoints."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from dense_motion.quantity_hidden_rule import PROGRAMS, calls
from dense_motion.quantity_product_source import PALETTES, movie, observe
from dense_motion.quantity_sign_compare import logits
from dense_motion.quantity_sign_exam import compare_heads
from dense_motion.quantity_three_signs import frozen_operations, physical_clip

PANELS=[(3,2,0,13),(2,3,1,12),(3,1,1,6),(3,2,7,10)]
NAMES=['plus','minus','times']


def trace(program,a,b):
    f,g,r=PROGRAMS[program]
    u=(a+b,a-b,a*b)[f]
    v=(a,b)[r]
    return u,v,(u+v,u-v,u*v)[g]


def card(rng,cell,n,empty):
    try:
        clip=movie(rng,2,cell,empty,remove_index=0)[1] if n==1 else movie(rng,n,cell,empty)
    except ValueError:
        return None
    return np.asarray(clip)[-1]


@torch.inference_mode()
def film(args):
    home,bank,c,k=args
    torch.set_num_threads(1)
    dest=home/f'quantity-sign-{bank}'
    ident=bank*1000000+c*10000+k
    rng=np.random.default_rng(ident)
    blank=np.full((128,128,3),PALETTES[c][0],dtype='u1')
    def read(im):
        if im is None:return [-1,-1]
        return [observe(home,im[None],blank,s) for s in (0,1)]
    output=np.full((len(PANELS),2,2,6),-1)
    samples={}
    for panel,(a,b,p,q) in enumerate(PANELS):
        z=trace(p,a,b)[-1]
        assert z==trace(q,a,b)[-1]
        start=[card(rng,c,n,blank) for n in (a,b,z)]
        x,y,end=map(read,start)
        for branch,program in enumerate((p,q)):
            f,g,r=PROGRAMS[program]
            u,reuse,_=trace(program,a,b)
            first,_=physical_clip(rng,c,NAMES[f],a,b)
            second,_=physical_clip(rng,c,NAMES[g],u,reuse)
            token=card(rng,c,reuse,blank)
            middle=read(None if first is None else first[-1])
            finish=read(None if second is None else second[-1])
            output[panel,branch]=np.array([x,y,middle,read(token),end,finish]).T
            if (k==0 or bank in (906,908)) and first is not None and second is not None and token is not None and all(t is not None for t in start):
                prefix=f'p{panel}b{branch}'
                samples[prefix+'roles']=np.stack([start[0],start[1],first[-1],token,start[2]])
                samples[prefix+'first']=first
                samples[prefix+'second']=second
    cards=[card(rng,c,n,blank) for n in range(1,11)]
    if samples:np.savez_compressed(dest/f'{ident}-sample.npz',**samples)
    return ident,output,np.array(list(map(read,cards))).T


def eligible(a,b,p,q):
    rows=[]
    for x,y in itertools.product(range(1,6),repeat=2):
        if x==y or (x,y)==(a,b):continue
        l,r=trace(p,x,y),trace(q,x,y)
        if min(l+r)>0 and max(l+r)<=10 and l[-1]!=r[-1]:
            rows.append((x,y))
    return rows


def choose(net,values,ending):
    # The same scalar comparator is used for action recognition and card matching.
    stub=torch.tensor(np.column_stack((ending,ending,ending)),dtype=torch.float32)
    score=logits(net,'shared-risk',stub,torch.tensor(values,dtype=torch.float32)).numpy()
    imax=score.argmax(1)
    valid=(score==score.max(1,keepdims=True)).sum(1)==1
    return imax,valid


@torch.inference_mode()
def run(home,bank):
    if bank==904 and not json.loads((home/'quantity-sign-902/decision.json').read_text())['qualified']:
        return
    dest=home/f'quantity-sign-{bank}';dest.mkdir(exist_ok=True)
    cache=dest/'material.npz'
    if not cache.exists():
        with ProcessPoolExecutor(4) as pool:
            rows=list(pool.map(film,[(home,bank,c,k) for c in range(4) for k in range(6)]))
        ids,obs,decks=map(np.array,zip(*rows))
        np.savez_compressed(cache,ids=ids,obs=obs,decks=decks)
    with np.load(cache) as z:ids,obs,decks=(z[k] for k in ('ids','obs','decks'))
    return score(home,bank,dest,ids,obs,decks)


@torch.inference_mode()
def score(home,bank,dest,ids,obs,decks):
    cell=ids%1000000//10000
    rng=np.random.default_rng(bank)
    layout=np.array([[i,*[rng.choice(np.flatnonzero(cell==j)) for j in rng.permutation([u for u in range(4) if u!=c])]] for i,c in enumerate(cell)])
    panels=[]
    smallest=1.
    for j,(a,b,p,q) in enumerate(PANELS):
        queries=eligible(a,b,p,q)
        assert queries
        hits=[];routes=[];branch_scores=[];all_reads=[]
        for s in (0,1):
            cal,left,right,out=(decks[ix,s] for ix in layout.T)
            calc=frozen_operations(home,s)
            net=compare_heads(home/'quantity-sign-compare',s,'shared-risk')[0]
            progs=[];valid=[]
            reads=[]
            for branch,program in enumerate((p,q)):
                x,y,u,r,end,finish=obs[:,j,branch,s].T
                f,fok=choose(net,calc(cal,x,y),u)
                g,gok=choose(net,calc(cal,u,r),end)
                k,kok=choose(net,np.column_stack((x,y)),r)
                progs.append((f*3+g)*2+k)
                valid.append(fok&gok&kok&(obs[:,j,branch,s]>0).all(1)&(end==finish))
                ref=trace(program,a,b);reads.append((obs[:,j,branch,s]==np.array([a,b,*ref,ref[-1]])).mean(0).tolist())
            selected=np.stack(progs,1);valid=np.stack(valid,1)
            routes.append(np.all((selected==[p,q])&valid,axis=1))
            qrows=[];single=[]
            for x,y in queries:
                pred=calls(calc,cal,left[:,x-1],right[:,y-1])
                dist=abs(pred[:,:,None]-out[:,None,:])
                win=(dist==dist.min(-1,keepdims=True)).astype(float)
                win/=np.maximum(1,win.sum(-1,keepdims=True))
                want=np.array([trace(program,x,y)[-1] for program in (p,q)])-1
                # Fixed double addition keeps the inferred reused side to isolate operation choice.
                methods=[(selected,valid),(selected[:,::-1],valid[:,::-1]),(selected%2,valid),
                         (np.tile([p,q],(len(ids),1)),np.ones_like(valid))]
                denom=(left[:,x-1]>0)&(right[:,y-1]>0)&(out>0).all(1)&(cal>0).all(1)
                unit=np.stack([win[np.arange(len(ids))[:,None],ix,want]*ok*denom[:,None] for ix,ok in methods],-1)
                qrows.append(unit.prod(1));single.append(unit.mean(0))
            hits.append(np.stack(qrows,1));branch_scores.append(single);all_reads.append(reads)
        h=np.array(hits);v=h.mean(1);pal=np.stack([h[:,cell==c].mean(1) for c in range(4)],1)
        decode=np.array(routes)
        smallest=min(smallest,v[...,[0,3]].min(),pal[:,[1,3]][...,[0,3]].min(),decode.mean(1).min(),*(decode[:,cell==c].mean(1).min() for c in (1,3)))
        panels.append(dict(worked=[a,b],programs=[p,q],queries=queries,joint=v.tolist(),by_camera=pal.tolist(),
                           both_decoded=decode.mean(1).tolist(),by_branch=np.array(branch_scores).tolist(),role_accuracy=all_reads))
        np.savez_compressed(dest/f'panel-{j}.npz',joint=h,decoded=decode)
    d=dict(qualified=bool(smallest>=.75),methods=['decoded','swapped inside observations','fixed double addition','given programs'],
           panels=panels,layouts=ids.tolist(),actions=PROGRAMS)
    (dest/'decision.json').write_text(json.dumps(d,indent=2))
    print(bank,d['qualified'],[(p['both_decoded'],np.array(p['joint']).min(1).round(3).tolist()) for p in panels],flush=True)
    return d


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path);p.add_argument('banks',type=int,nargs='+');args=p.parse_args()
    for bank in args.banks:run(args.home.resolve(),bank)
