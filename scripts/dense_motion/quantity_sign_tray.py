"""Transfer only the physical worked demonstrations into a separate 3-D tray renderer."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np
import torch
from dense_motion.quantity_operator_stocks import render_states
from dense_motion.quantity_range import paths
from dense_motion.quantity_product_source import observe,arrival_read
from dense_motion.quantity_three_signs import DEMOS,one
from dense_motion.quantity_sign_exam import exam
from resize_lesson.render import build,scene,Reject


def tray(args):
    home,c,k,*banks=args;torch.set_num_threads(1)
    bank=banks[0] if banks else 872
    ident=bank*1000000+10000*c+k;totals=(6,4,8,8,6,2,3,4)
    try:data,meta,movies=build(ident,c,True,paths=paths,stock_counts=totals)
    except Reject as exc:return ident,str(exc),None
    rng=np.random.default_rng([ident,31]);base=scene(ident,c)
    keep=data['box'].repeat(8,0).repeat(8,1)&~data['hopper'];empty=data['empty'];readings=[];examples={}
    for i,(op,a,b) in enumerate(DEMOS):
        n=totals[i];order=rng.permutation(n);src=movies[i][1][::4];row=meta['meta'][i]
        if op=='times':
            removals=[n-b*h for h in range(1,a+1)]
            images,error=render_states(base,row,None,removals,keep,empty,src,order=order)
            if error:return ident,error,None
            times=np.sort(rng.choice(np.arange(1,11),a,replace=False))
            clip=np.repeat(empty[None],12,axis=0)
            for when,frame in zip(times,images[:,2]):clip[when:]=frame
            clip=np.where(keep[None,:,:,None],clip,empty)
            values=[arrival_read(home,clip,empty,s) for s in (0,1)]
        else:
            whole,error=render_states(base,row,None,(b,0),keep,empty,src,order=order)
            if error:return ident,error,None
            bundle,error=render_states(base,row,None,(n-b,),keep,empty,src,order=order[::-1])
            if error:return ident,error,None
            rest,full=whole[:,2];right=bundle[0,2]
            clip=np.stack((rest,right,full) if op=='plus' else (full,right,rest))
            clip=np.where(keep[None,:,:,None],clip,empty)
            values=[[observe(home,x[None],empty,s) for x in clip] for s in (0,1)]
        examples[f'demo{i}']=clip;readings.append(values)
    dest=home/f'quantity-sign-{bank}'
    np.savez_compressed(dest/f'{ident}-samples.npz',**examples)
    return ident,'',readings


def run(home):
    comp=home/'quantity-sign-868/decision.json'
    if not comp.exists() or not json.loads(comp.read_text())['qualified']:return
    chosen=json.loads(comp.read_text())['selector']
    dest=home/'quantity-sign-872';dest.mkdir(exist_ok=True)
    flat=home/'quantity-sign-873';flat.mkdir(exist_ok=True)
    admitted=[[] for _ in range(4)];attempts=[]
    with ProcessPoolExecutor(6) as pool:
        for first in range(0,96,3):
            draws=[(home,c,k) for c in range(4) if len(admitted[c])<6 for k in range(first,min(first+3,96))]
            if not draws:break
            for ident,reason,obs in pool.map(tray,draws):
                attempts.append(dict(ident=ident,reason=reason))
                if obs is not None:admitted[ident%1000000//10000].append((ident,obs))
        selected=[r for group in admitted for r in group[:6]]
        d=dict(qualified=len(selected)==24,admitted=[len(v) for v in admitted],selected=[int(r[0]) for r in selected],attempts=attempts)
        (dest/'admission.json').write_text(json.dumps(d,indent=2)+'\n')
        if not d['qualified']:return
        ids=np.array(d['selected'])
        flatrows=list(pool.map(one,[(home,int(i%1000000//10000),int(i%10000),873) for i in ids]))
    tile_ids,flat_obs,decks=map(np.array,zip(*flatrows));obs=np.array([v for _,v in selected])
    np.savez_compressed(dest/'material.npz',ids=ids,obs=obs,decks=decks)
    np.savez_compressed(flat/'material.npz',ids=tile_ids,obs=flat_obs,decks=decks)
    exp=np.array([[4,2,6],[4,2,2],[4,2,8],[8,2,6],[3,2,6]])
    for folder,values,bank in ((flat,flat_obs,873),(dest,obs,872)):
        exam(home,bank,chosen,rng_bank=872)
        scores=json.loads((folder/f'{chosen}.json').read_text())
        (folder/'transfer.json').write_text(json.dumps(dict(qualified=scores['qualified'],selector=chosen,
            exact_by_demo=(values==exp[None,:,None,:]).all(-1).mean(0).tolist(),joint=scores['joint'],by_palette=scores['by_palette']),indent=2)+'\n')
        print(bank,scores['qualified'],np.array(scores['joint'])[...,0],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path);run(p.parse_args().home.resolve())
