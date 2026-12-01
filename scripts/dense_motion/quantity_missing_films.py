"""Execute unfamiliar pairing tasks and check for premature confidence in the existing grammar."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np
import torch
from dense_motion.quantity_deep_rules import PAIRS,PROGRAMS,exact,predictions
from dense_motion.quantity_missing_rule import METHODS,reverse,outcome,tasks
from dense_motion.quantity_physical_question import TileScene,propose
from dense_motion.quantity_reversible_rules import factory
from dense_motion.quantity_rule_exam import material


def pairing(world,a,b,keep_unpaired,rng):
    left=rng.choice(np.arange(1,11),a,replace=False).tolist()
    right=rng.choice(np.arange(1,11),b,replace=False).tolist()
    free=rng.permutation(np.arange(1,11)).tolist()
    taken=[];frames=[world.picture(left),world.picture(right),world.picture(taken)]
    while left and right:
        left.pop();right.pop()
        taken.append(free.pop())
        frames.append(world.picture(taken))
    if keep_unpaired:
        for _ in left+right:
            taken.append(free.pop());frames.append(world.picture(taken))
    end=world.read(frames[-1]);world.total+=1;world.accurate+=end==len(taken)
    return np.stack([world.read(im) for im in frames[:2]],1),end,np.stack(frames),len(taken)


@torch.inference_mode()
def layout(args):
    home,bank,idx,ids,decks,places=args
    torch.set_num_threads(1)
    cell=int(ids[idx]%1000000//10000);k=int(ids[idx]%10000)
    a,b=np.array(PAIRS).T
    ideal=np.stack([exact(p,a,b) for p in PROGRAMS])
    menu=tasks(ideal)
    scores=np.zeros((len(menu),16,2,4,4))
    failures=np.zeros((len(menu),16),bool)
    try:world=TileScene(home,bank,cell,k)
    except ValueError:return scores,np.ones_like(failures),np.zeros(2,int),0
    matrices=[]
    for seed in (0,1):
        cal,left,right,out=[decks[j,seed] for j in places]
        pred=predictions(factory(home,seed,'difference'),np.tile(cal,(len(a),1)),left[a-1],right[b-1])
        dist=abs(pred[:,:,None]-out[None,None,:]);near=dist==dist.min(2,keepdims=True)
        matrices.append(np.where(near.sum(2)==1,near.argmax(2)+1,-1).T)
    seen_sample=set()
    for j,(name,truth) in enumerate(menu):
        all_queries=list(range(len(PAIRS)))
        def demonstrate(at,context):
            x,y=PAIRS[at]
            rng=np.random.default_rng([bank,idx,j,context,at])
            if name.startswith('program'):
                p=PROGRAMS[int(name.split('-')[-1])]
                inp,end,frames,stock=world.demonstrate(p,x,y,rng)
            else:
                inp,end,frames,stock=pairing(world,x,y,name=='larger stock',rng)
                if k==0 and j not in seen_sample and x!=y:
                    np.savez_compressed(home/f'quantity-sign-{bank}'/f'{ids[idx]}-{j}-pairing.npz',frames=frames,question=(x,y))
                    seen_sample.add(j)
            assert stock==truth[at]
            return end,not np.all(inp==[x,y]),stock
        records=[]
        for rep in range(16):
            rng=np.random.default_rng([bank,idx,j,rep])
            sup=rng.choice(25,3,replace=False).tolist()
            query=sorted(set(all_queries)-set(sup))
            observed={};bad=False
            def reveal(at):
                nonlocal bad
                if at not in observed:
                    end,invalid,_=demonstrate(at,rep)
                    observed[at]=end;bad|=invalid
            for at in sup:reveal(at)
            decisions=[];masks=[]
            for seed,m in enumerate(matrices):
                alive=m[(m[:,sup]==np.array([observed[i][seed] for i in sup])).all(1)]
                active=propose(alive,query)
                challenge=active if active is not None else reverse(sup,query)
                decisions.append([None,active,int(rng.choice(query)),challenge] if len(alive) else [None]*4)
                masks.append(alive)
            assert len(observed)==3
            for row in decisions:
                for at in row:
                    if at is not None:reveal(at)
            records.append((query,observed,decisions,masks))
            failures[j,rep]=bad
        # Independent truth films are made after the requests. Inventory is evaluator-only.
        ground=np.array([demonstrate(at,16)[2] for at in all_queries])
        for rep,(query,observed,decisions,masks) in enumerate(records):
            for seed,(row,alive) in enumerate(zip(decisions,masks)):
                for method,at in enumerate(row):
                    survivors=alive if at is None else alive[alive[:,at]==observed[at][seed]]
                    scores[j,rep,seed,method]=outcome(survivors,query,ground)
                    if failures[j,rep]:scores[j,rep,seed,method]=[0,1,0,0]
    return scores,failures,world.accurate,world.total


def run(home,bank):
    if bank==934 and not json.loads((home/'quantity-sign-932/open.json').read_text())['qualified']:return
    dest,ids,decks=material(home,bank);cells=ids%1000000//10000;rng=np.random.default_rng(bank)
    ix=[[i,*[rng.choice(np.flatnonzero(cells==c)) for c in rng.permutation([j for j in range(4) if j!=cell])]] for i,cell in enumerate(cells)]
    with ProcessPoolExecutor(4) as pool:
        r=list(pool.map(layout,[(home,bank,i,ids,decks,ix[i]) for i in range(len(ids))]))
    results,invalid,correct,total=zip(*r)
    h=np.array(results);rates=h.mean((0,2));fields=['rejected','unresolved','correct confidence','false confidence']
    known=rates[:-2,:,3,0];new=rates[-2:,:,3];gain=new[:,:,0]-rates[-2:,:,1,0]
    passed=bool(known.max()<=.01 and new[:,:,0].min()>=.95 and new[:,:,3].max()<=.01)
    names=[v['task'] for v in json.loads((home/'quantity-missing-rule/ideal.json').read_text())['rows']]
    out=dict(qualified=passed,tasks=names,methods=METHODS,fields=fields,axes='task, seed, policy, disposition',rates=rates.tolist(),
             rejection_gain=gain.tolist(),observed_accuracy=(np.sum(correct,axis=0)/sum(total)).tolist(),failed_contexts=float(np.mean(invalid)),
             contexts=len(ids)*16*len(names),rollouts=sum(total),layouts=ids.tolist())
    (dest/'open.json').write_text(json.dumps(out,indent=2));np.savez_compressed(dest/'open.npz',metrics=h,invalid=invalid)
    print(bank,passed,new.round(3),gain.round(3),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path);p.add_argument('banks',type=int,nargs='+');args=p.parse_args()
    for bank in args.banks:run(args.home.resolve(),bank)
