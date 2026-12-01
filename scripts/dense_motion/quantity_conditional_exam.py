"""Can physical exhaustion ground a conditional and extend known rule coverage?"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from dense_motion.quantity_deep_rules import PAIRS,PROGRAMS,exact,predictions
from dense_motion.quantity_exhaustion_fit import ARMS,features,model
from dense_motion.quantity_missing_films import pairing
from dense_motion.quantity_missing_rule import reverse,tasks
from dense_motion.quantity_physical_question import TileScene,propose
from dense_motion.quantity_reversible_rules import factory
from dense_motion.quantity_rule_exam import material

GRID=PAIRS+[p for p in itertools.product(range(1,11),repeat=2) if max(p)>5]
CASES=(*ARMS,'without conditional')


def change_shapes(world):
    old=world.regions.copy()
    glyphs=world.blank.copy();regions=np.zeros_like(old)
    yy,xx=np.indices(old.shape)
    for ident in range(1,11):
        r,c=np.where(old==ident)
        cy,cx=(r.min()+r.max())/2,(c.min()+c.max())/2
        dy=(yy-cy)/max(1,(np.ptp(r)+1)/2)
        dx=(xx-cx)/max(1,(np.ptp(c)+1)/2)
        mask=(dy*dy+dx*dx<=1) if ident%2 else (abs(dy)+abs(dx)<=1)
        if np.any(mask&(regions>0)):raise ValueError('Overlap in changed shapes')
        colors=world.full[r,c]
        i=np.argmax(abs(colors.astype('i2')-world.blank[0,0]).max(1))
        glyphs[mask]=colors[i];regions[mask]=ident
    world.full=glyphs;world.regions=regions;world.cache.clear()


def relation(net,arm,x):
    scores=net(features(torch.tensor(x,dtype=torch.float32),arm))
    best=scores==scores.max(1,keepdim=True).values
    return np.where(best.sum(1).numpy()==1,scores.argmax(1).numpy(),-1)


def branches(rel,left,right):
    result=[]
    for zero,one in itertools.product((left,right),repeat=2):
        result.append(np.select((rel==0,rel==1,(rel==2)&(left==right)),(zero,one,left),default=-1))
    return np.stack(result)


def read_net(home,seed,arm):
    net=model(arm).eval()
    net.load_state_dict(torch.load(home/'quantity-exhaustion/results'/f'{seed}-{arm}.pt',map_location='cpu',weights_only=True))
    return net


def filmed_relation(home,bank,c,k,changed):
    world=TileScene(home,bank,c,k)
    if changed:change_shapes(world)
    rng=np.random.default_rng([bank,c,k,changed])
    initial=[];terminal=[];samples={}
    for a,b in GRID:
        left=rng.choice(np.arange(1,11),a,replace=False).tolist()
        right=rng.choice(np.arange(1,11),b,replace=False).tolist()
        start=[world.picture(left),world.picture(right)]
        initial.append(np.stack([world.read(im) for im in start],1))
        keep=k==0 and (a,b) in [(7,5),(5,7),(8,8)]
        movie=[np.concatenate(start,axis=1)] if keep else []
        while left and right:
            left.pop(int(rng.integers(len(left))));right.pop(int(rng.integers(len(right))))
            if keep:movie.append(np.concatenate([world.picture(left),world.picture(right)],axis=1))
        l=np.array_equal(world.picture(left),world.blank);r=np.array_equal(world.picture(right),world.blank)
        terminal.append(2 if l and r else 0 if l else 1 if r else -1)
        if keep:samples[f'{a}-{b}']=np.stack(movie)
    if samples:np.savez_compressed(home/f'quantity-sign-{bank}'/f'{c}-{changed}-exhaustion.npz',**samples)
    return world,np.array(initial),np.array(terminal)


def grounds(m,query,truth):
    if not len(m):return False
    return bool((m[:,query]==truth[query]).all())


@torch.inference_mode()
def layout(args):
    home,bank,i,ids,decks,places=args
    torch.set_num_threads(1);c=int(ids[i]%1000000//10000);k=int(ids[i]%10000)
    nets=[[read_net(home,s,arm) for arm in ARMS] for s in (0,1)]
    relations=[];perceptions=[]
    for changed in (0,1):
        w,inp,target=filmed_relation(home,bank,c,k,changed)
        if changed==k%2:world=w
        perceptions.append((inp==np.array(GRID)[:,None,:]).all(2))
        relations.append(np.stack([np.stack([relation(net,arm,inp[:,s])==target for net,arm in zip(nets[s],ARMS)]) for s in (0,1)]))
    a,b=np.array(GRID).T
    ideal=np.stack([exact(p,a,b) for p in PROGRAMS])
    menu=tasks(ideal[:,:25]);matrices=[]
    for seed in (0,1):
        cal,left,right,out=[decks[j,seed] for j in places]
        x,y=left[a-1],right[b-1]
        pred=predictions(factory(home,seed,'difference'),np.tile(cal,(len(a),1)),x,y)
        dist=abs(pred[:,:,None]-out[None,None,:]);nearest=dist==dist.min(2,keepdims=True)
        base=np.where(nearest.sum(2)==1,nearest.argmax(2)+1,-1).T
        arms=[]
        for arm,net in zip(ARMS,nets[seed]):
            extra=branches(relation(net,arm,np.column_stack((x,y))),x,y)
            # Numerical card bindings use the independently observed answer deck.
            err=abs(extra[:,:,None]-out[None,None,:]);near=err==err.min(2,keepdims=True)
            ix=np.where((near.sum(2)==1)&(extra>0),near.argmax(2)+1,-1)
            arms.append(np.vstack((base,ix)))
        matrices.append([*arms,base])
    adaptive=bank in (946,948)
    scores=np.zeros((7,16,2,5 if adaptive else 4,2,2),bool) # task, context, seed, arm, three/four, ordinary/held
    requests=[];opened=np.zeros((7,16,2,2),bool)
    for j,(name,small_truth) in enumerate(menu):
        def show(at,rep):
            x,y=GRID[at];rng=np.random.default_rng([bank,i,j,rep,at])
            if name.startswith('program'):
                inp,end,_,stock=world.demonstrate(PROGRAMS[int(name.split('-')[-1])],x,y,rng)
            else:inp,end,_,stock=pairing(world,x,y,name=='larger stock',rng)
            return np.where((inp==[x,y]).all(1),end,-1),stock
        contexts=[]
        for rep in range(16):
            rng=np.random.default_rng([bank,i,j,rep])
            sup=rng.choice(25,3,replace=False).tolist();q=sorted(set(range(25))-set(sup))
            obs={u:show(u,rep)[0] for u in sup}
            chosen=[];matches=[]
            for s in (0,1):
                for m in matrices[s]:
                    alive=m[(m[:,sup]==[obs[u][s] for u in sup]).all(1)]
                    ask=propose(alive,q) if len(alive) else None
                    if ask is None and len(alive):ask=reverse(sup,q)
                    chosen.append(ask);matches.append(alive)
            for ask in chosen:
                if ask is not None and ask not in obs:obs[ask]=show(ask,rep)[0]
            contexts.append((sup,q,obs,chosen,matches))
            requests.append([j,rep,sup,chosen])
        valid=list(range(100 if j>=5 else 25))
        truth=np.array([show(at,16)[1] for at in valid])
        assert np.array_equal(truth[:25],small_truth)
        for rep,(sup,q,obs,chosen,matches) in enumerate(contexts):
            for n,(ask,before) in enumerate(zip(chosen,matches)):
                s,arm=divmod(n,4)
                after=before if ask is None else before[before[:,ask]==obs[ask][s]]
                for t,m in enumerate((before,after)):
                    scores[j,rep,s,arm,t,0]=grounds(m,q,truth)
                    if j>=5:scores[j,rep,s,arm,t,1]=grounds(m,list(range(25,100)),truth)
            if adaptive:
                for s in (0,1):
                    original=matches[s*4+3];ask=chosen[s*4+3]
                    for t,shown in enumerate((sup,sup if ask is None else sup+[ask])):
                        compatible=original if t==0 or ask is None else original[original[:,ask]==obs[ask][s]]
                        if not len(compatible):
                            opened[j,rep,s,t]=True
                            expanded=matrices[s][0]
                            compatible=expanded[(expanded[:,shown]==[obs[u][s] for u in shown]).all(1)]
                        scores[j,rep,s,4,t,0]=grounds(compatible,q,truth)
                        if j>=5:scores[j,rep,s,4,t,1]=grounds(compatible,list(range(25,100)),truth)
    return np.array(relations),np.array(perceptions),scores,requests,opened


def run(home,bank):
    adaptive=bank in (946,948)
    if bank==948 and not json.loads((home/'quantity-sign-946/conditional.json').read_text())['qualified']:return
    if bank==940 and not json.loads((home/'quantity-sign-938/conditional.json').read_text())['qualified']:return
    dest,ids,decks=material(home,bank);cells=ids%1000000//10000;rng=np.random.default_rng(bank)
    ix=[[i,*[rng.choice(np.flatnonzero(cells==q)) for q in rng.permutation([n for n in range(4) if n!=c])]] for i,c in enumerate(cells)]
    with ProcessPoolExecutor(4) as pool:rows=list(pool.map(layout,[(home,bank,i,ids,decks,ix[i]) for i in range(len(ids))]))
    rel,obs,h,asks,opened=zip(*rows);rel=np.array(rel);h=np.array(h)
    grid=np.array(GRID);x,y=grid.T;held=np.arange(100)>=25
    by_slice={name:rel[...,mask].mean((0,-1)).tolist() for name,mask in [('seen',~held),('held',held),('left smaller',held&(x<y)),('right smaller',held&(x>y)),('equal',held&(x==y))]}
    v=h.mean((0,2));primary=4 if adaptive else 0
    baseline=h[:,:5,:,:,3,1,0];prime=h[:,:5,:,:,primary,1,0]
    reg=(baseline&~prime).sum((0,2))/np.maximum(1,baseline.sum((0,2)))
    qualified=bool(min(np.array(by_slice[k])[:,:,0].min() for k in ('held','left smaller','right smaller','equal'))>=.95 and v[-2:,:,primary,1,0].min()>=.90 and reg.max()<=.01 and (not adaptive or v[-2:,:,primary,1,1].min()>=.90))
    d=dict(qualified=qualified,grid=GRID,relation_axes='shape, seed, trained arm',relation=by_slice,read_accuracy=np.array(obs).mean((0,2)).tolist(),
           methods=(*CASES,'after contradiction') if adaptive else CASES,opened=np.mean(opened,(0,2)).tolist(),task_axes='task, seed, arm, three/four examples, ordinary/held',task_scores=v.tolist(),known_regression=reg.tolist(),layouts=ids.tolist())
    (dest/'conditional.json').write_text(json.dumps(d,indent=2));np.savez_compressed(dest/'conditional.npz',relation=rel,rule=h)
    (dest/'chosen-questions.json').write_text(json.dumps(asks))
    print(bank,qualified,'ordinary / held',np.round(v[-2:,:,primary,1,:],4),'regression',reg.max(),'relation',np.array(by_slice['held'])[:,:,0],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path);p.add_argument('banks',type=int,nargs='+');args=p.parse_args()
    for bank in args.banks:run(args.home.resolve(),bank)
