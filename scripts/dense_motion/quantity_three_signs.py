"""Check whether physical worked examples disambiguate three frozen arithmetic operations."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
import numpy as np
import torch
from scipy.ndimage import label

from dense_motion.quantity_arrival_exam import read,stop_tables
from dense_motion.quantity_product_source import PALETTES,materials,deliveries,movie,observe,arrival_read
from dense_motion.quantity_product_transfer import addition,repeat
from dense_motion.quantity_worked_fit import network

DEMOS=[('plus',4,2),('minus',4,2),('times',4,2),('minus',8,2),('times',3,2)]
SETS=[[0,1,2],[0,3,4]]
QUERY=[(5,2),(4,1)]


def physical_triple(home,rng,cell,op,a,b):
    total=a+b if op=='plus' else a if op=='minus' else a*b
    # The grouping renderer needs equal groups; union/removal only need the underlying tiles.
    ng=a if op=='times' else 1
    result=materials(rng,total,cell,group_counts=(ng,ng),require_distinct_motion=False)
    if result is None:return np.full((2,3),-1),None
    full=result[0][0,0];empty=result[-1]
    if op=='times':
        clip=deliveries(rng,result,empty)
        if clip is None:return np.full((2,3),-1),None
        return np.array([arrival_read(home,clip,empty,s) for s in (0,1)]),clip
    regions,n=label(np.any(full!=empty,axis=-1),np.ones((3,3)))
    if n!=total:return np.full((2,3),-1),None
    chosen=rng.choice(np.arange(1,n+1),b,replace=False)
    bundle=np.isin(regions,chosen)[...,None]
    right=np.where(bundle,full,empty);rest=np.where(bundle,empty,full)
    roles=np.stack((rest,right,full) if op=='plus' else (full,right,rest))
    counts=[[observe(home,im[None],empty,s) for im in roles] for s in (0,1)]
    return np.array(counts),roles


def one(args):
    home,c,k,bank=args;rng=np.random.default_rng([bank,c,k]);torch.set_num_threads(1)
    ident=bank*1000000+10000*c+k;folder=home/('quantity-three-signs' if bank==856 else f'quantity-sign-{bank}');empty=np.full((128,128,3),PALETTES[c][0],dtype='u1')
    obs=[];samples={};deck=np.full((2,10),-1)
    for m,(op,a,b) in enumerate(DEMOS):
        count,frames=physical_triple(home,rng,c,op,a,b);obs.append(count)
        if k==0 and frames is not None:samples[f'demo{m}']=frames
    for q in range(1,11):
        try:clip=np.array(movie(rng,2,c,empty,remove_index=0)[1] if q==1 else movie(rng,q,c,empty))
        except ValueError:continue
        deck[:,q-1]=[observe(home,clip,empty,s) for s in (0,1)]
    if samples:np.savez_compressed(folder/f'{ident}-samples.npz',**samples)
    return ident,obs,deck


def frozen_operations(home,s):
    with np.load(home/'quantity-binary-addition/results/binary.npz') as z:w=z['weights'][s,0]
    tab=stop_tables(read(home,s,'observed'))[0][1]
    state=torch.load(home/'quantity-worked-operation/results'/f'{s}-0.pt',weights_only=True,map_location='cpu')
    net=network().eval();net.load_state_dict(state['net']);mu,sd=state['mean'],state['std']
    def predict(cards,a,b):
        a=np.broadcast_to(a,(len(cards),));b=np.broadcast_to(b,a.shape)
        x=np.column_stack((cards[:,[5,1,3]],a,b))
        diff=net(torch.tensor((x-mu)/sd,dtype=torch.float32)).flatten().numpy()*sd+mu
        stops=tab[np.clip(a.astype(int),0,10)]
        return np.stack((addition(w,a,b),diff,np.where(stops,repeat(w,stops,b,False),np.nan)),axis=-1)
    return predict


@torch.inference_mode()
def run(home):
    if not json.loads((home/'quantity-product-854/memory.json').read_text())['qualified']:return
    dest=home/'quantity-three-signs';dest.mkdir(exist_ok=True)
    with ProcessPoolExecutor(4) as pool:records=list(pool.map(one,[(home,c,k,856) for c in range(4) for k in range(6)]))
    ids,obs,decks=map(np.array,zip(*records));cells=ids%1000000//10000;rng=np.random.default_rng(856)
    results=[];all_single=[]
    for s in (0,1):
        experts=frozen_operations(home,s)
        rows=[];singles=[]
        for i in range(len(ids)):
            j,k,l=np.array([(j,k,l) for j in range(len(ids)) for k in range(len(ids)) for l in range(len(ids)) if len({cells[i],cells[j],cells[k],cells[l]})==4]).T
            cards=decks[l,s]
            # The answer deck is independently permuted for each observed teaching and query context.
            perm=rng.random(cards.shape).argsort(axis=1);options=np.take_along_axis(cards,perm,axis=1)
            board=[];by_single=[]
            for ds in SETS:
                demos=obs[i,ds,s]
                # Randomly assign glyphs to meanings, then address only the example bound to that glyph.
                glyphs=np.argsort(rng.random((len(l),3)),axis=1)
                by_glyph=demos[np.argsort(glyphs,axis=1)]
                picked=[]
                for meaning in range(3):
                    e=by_glyph[np.arange(len(l)),glyphs[:,meaning]]
                    err=abs(experts(cards,e[:,0],e[:,1])-e[:,2,None])
                    err=np.where(np.isfinite(err),err,np.inf)
                    selector=(err==err.min(1,keepdims=True)).astype(float)
                    selector/=selector.sum(1,keepdims=True);selector*=np.all(e>0,1)[:,None]
                    picked.append(selector)
                scores=[];ss=[]
                for a,b in QUERY:
                    x,y=decks[j,s,a-1],decks[k,s,b-1];pred=experts(cards,x,y)
                    delta=abs(pred[:,:,None]-options[:,None]);near=(delta==np.min(delta,axis=-1,keepdims=True)).astype(float)
                    near/=np.maximum(1,near.sum(-1,keepdims=True))
                    valid=(x>0)&(y>0)&(cards>0).all(1)
                    meanings=[]
                    for m,target in enumerate((a+b,a-b,a*b)):
                        h=(near*(perm[:,None]+1==target)).sum(-1)*valid[:,None]
                        meanings.append(np.stack(((h*picked[m]).sum(1),h[:,0],(h*picked[(m+1)%3]).sum(1),h[:,m]),axis=1))
                    sm=np.stack(meanings);scores.append(sm.prod(0).mean(0));ss.append(sm.mean(1))
                board.append(scores);by_single.append(ss)
            rows.append(board);singles.append(by_single)
        results.append(rows);all_single.append(singles)
    hits=np.array(results);v=hits.mean(1);p=hits.reshape(2,4,6,2,2,4).mean(2)
    passed=bool(v[...,0].min()>=.75 and p[:,[1,3],...,0].min()>=.75 and (v[...,0]-v[...,1:3].max(-1)).min()>=.25)
    exp=np.array([[4,2,6],[4,2,2],[4,2,8],[8,2,6],[3,2,6]])
    result=dict(qualified=passed,methods=['supplied selector','fixed addition','shifted glyph lookup','given meaning'],
      contrasts=['same worked operands','same worked result'],queries=QUERY,joint=v.tolist(),by_palette=p.tolist(),per_meaning=np.mean(all_single,axis=1).tolist(),
      demo_accuracy=(obs==exp[None,:,None,:]).all(-1).mean(0).tolist(),layouts=ids.tolist())
    np.savez_compressed(dest/'layouts.npz',ids=ids,observations=obs,decks=decks,joint=hits)
    (dest/'decision.json').write_text(json.dumps(result,indent=2)+'\n');print(passed,v[...,0],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path);run(p.parse_args().home.resolve())
