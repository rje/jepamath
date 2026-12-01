"""Compare frozen sum and nonlinear quantity representations under physical interventions."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path

import numpy as np

from dense_motion.quantity_card_binding import balanced_weights,credit
from dense_motion.quantity_range import extract,prepare
from dense_motion.quantity_remove_one import evaluate as qualify_removals


def panel(full,reduced,out):
    rec=json.loads((reduced/'admission.json').read_text())
    if not rec['qualified']:return False
    pairs=rec['ids'];ids=np.asarray(pairs).flatten()
    cells=(ids%1000000)//10000
    for folder in (full,reduced):
        (folder/'sum-features').mkdir(exist_ok=True)
        with ProcessPoolExecutor(4) as pool:
            list(pool.map(partial(extract,pre_readout=True),[(folder,i) for i in ids]))
    out.mkdir(parents=True,exist_ok=True)
    data={}
    rng=np.random.default_rng(7381)
    weights=balanced_weights(cells[::2],rng)
    w=weights[:,:,None]*balanced_weights(cells[::2],rng)[:,None,:]*(cells[::2,None]!=cells[None,::2])
    w=w/w.sum((1,2),keepdims=True)
    for stage in ('emb','summed'):
        archives=[]
        for folder in (full,reduced):
            rows=[]
            for i in ids:
                with np.load(folder/'sum-features'/f'{i}.npz') as z:rows.append(z[stage][:,0])
            archives.append(np.asarray(rows).reshape(len(ids),4,2,2,-1))
        original,removed=archives
        dif=original-removed
        length=np.linalg.norm(dif,axis=-1)
        unit=dif/np.maximum(length[...,None],1e-15)
        direction=[]
        for k in range(3):
            terms=np.einsum('irsd,jtsd->ijrts',unit[:,k],unit[:,k+1])
            direction.append(terms[cells[:,None]!=cells].mean((0,1,2)))
        memory=((original[::2]+original[1::2])*.5).transpose(0,2,1,3,4).reshape(len(ids),4,2,-1)
        n=len(ids)//2
        hit=np.zeros((n,n,2,2,3));identity=np.zeros((n,n,4,2))
        for i,row in enumerate(memory):
            ix=np.flatnonzero(cells!=cells[i]);answer=memory[ix]
            dist=((row[:,None,None]-answer)**2).sum(-1)
            correct=credit(dist,2)[np.arange(4),: ,np.arange(4)].transpose(1,0,2)
            np.add.at(identity[i//2],ix//2,correct/4)
            for start in (1,2):
                demo=3-start
                choices=[]
                for d in (-1,1):
                    pred=row[start]+row[demo+d]-row[demo]
                    dist=((pred-answer)**2).sum(-1)
                    choices.append(credit(dist,1)[:,start+d])
                np.add.at(hit[i//2,:,start-1],ix//2,np.stack([*choices,choices[0]*choices[1]],axis=-1)/4)
        mask=cells[::2,None]!=cells[None,::2]
        r=hit[mask].mean(0);same=identity[mask].mean(0)
        boot=np.tensordot(w,hit,axes=((1,2),(0,1)))
        norm=length.mean((0,2))
        data[stage]=dict(equality=same.tolist(),scores=r.tolist(),interval=np.quantile(boot,[.025,.975],axis=0).tolist(),
                         mean_adjacent_cosine=np.array(direction).tolist(),relative_displacement=(norm/norm[0]).tolist())
    a=np.asarray(data['summed']['scores']);b=np.asarray(data['emb']['scores'])
    gain=(a[:,:,:2]-b[:,:,:2]).mean((0,2))
    check=dict(grounding=bool(np.min(data['summed']['equality'])>=.75),behavior=bool(a[:,:,:2].min()>=.75 and a[:,:,2].min()>=.65),gain=bool((gain>=.05).all()))
    result=dict(qualified=all(check.values()),checks=check,mean_gain=gain.tolist(),stages=data,layouts=len(ids),
                axes='scores: start five or six, seed, departure/arrival/both; equality: quantity four through seven, seed')
    (out/'scores.json').write_text(json.dumps(result,indent=2)+'\n')
    return result['qualified']


def run(home):
    study=home/'quantity-worked-format'
    passed=all(json.loads((study/path).read_text())['qualified'] for path in ('retention/scores.json','development/decision.json'))
    if passed and not (study/'independent/decision.json').exists():return
    if passed and json.loads((study/'independent/decision.json').read_text())['qualified']:return
    root=home/'quantity-step-geometry'
    if panel(home/'quantity-range-wider',home/'quantity-remove-one',root/'development'):
        fresh=home/'quantity-geometry-confirm-full';less=home/'quantity-geometry-confirm-reduced'
        prepare(fresh,738)
        qualify_removals(fresh,less)
        if (less/'admission.json').exists():panel(fresh,less,root/'independent')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path)
    run(p.parse_args().home.resolve())
