"""Let the learner request a physical demonstration before the teacher executes it."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import label
import torch
from dense_motion.quantity_ask_example import consensus
from dense_motion.quantity_deep_rules import PAIRS,PROGRAMS,exact,predictions
from dense_motion.quantity_product_source import PALETTES,movie,observe
from dense_motion.quantity_reversible_rules import factory
from dense_motion.quantity_rule_exam import material


class TileScene:
    def __init__(self,home,bank,cell,k):
        self.home=home
        self.blank=np.full((128,128,3),PALETTES[cell][0],dtype='u1')
        rng=np.random.default_rng([bank,cell,k,928])
        self.full=np.array(movie(rng,10,cell,self.blank)[0])
        self.regions,n=label(np.any(self.full!=self.blank,axis=-1),np.ones((3,3)))
        if n!=10:raise ValueError('ten distinct staging sites required')
        self.cache={}
        self.total=0
        self.accurate=np.zeros(2,int)

    def picture(self,stock):
        chosen=np.zeros(11,bool)
        chosen[stock]=True
        return np.where(chosen[self.regions,None],self.full,self.blank)

    def read(self,image):
        key=hashlib.blake2b(image.tobytes(),digest_size=16).digest()
        if key not in self.cache:self.cache[key]=np.array([observe(self.home,image[None],self.blank,s) for s in (0,1)])
        return self.cache[key]

    def demonstrate(self,program,a,b,rng,record=False):
        # Input cards and actual stock use physical site identities. Only the detector
        # readings enter the question policy. The hidden teacher executes each action.
        left=rng.choice(np.arange(1,11),a,replace=False).tolist()
        right=rng.choice(np.arange(1,11),b,replace=False).tolist()
        stock=list(left)
        frames=[self.picture(left),self.picture(right),self.picture(stock)]
        def deposit(bundle):
            free=rng.permutation([i for i in range(1,11) if i not in stock]).tolist()
            for _ in bundle:
                if not free:raise ValueError('physical tray overflow')
                stock.append(free.pop())
            frames.append(self.picture(stock))
        def act(op,bundle):
            if op==0:deposit(bundle)
            elif op==1:
                for _ in bundle:
                    if not stock:raise ValueError('physical tray underflow')
                    stock.pop(int(rng.integers(len(stock))))
                frames.append(self.picture(stock))
            else:
                previous=list(stock)
                stock.clear();frames.append(self.picture(stock))
                for _ in previous:deposit(bundle)
        act(program[0],right)
        for stage in program[1:]:act(stage//2,(left,right)[stage%2])
        result=self.read(frames[-1])
        self.total+=1
        self.accurate+=result==len(stock) # physical inventory is audit-only
        inputs=np.stack([self.read(frames[0]),self.read(frames[1])],1)
        return inputs,result,np.stack(frames) if record else None,len(stock)


def propose(patterns,query):
    distinct=np.unique(patterns[:,query],axis=0)
    if len(distinct)<2:return None
    disagreement=[]
    for col in distinct.T:
        tally=np.bincount(col+1,minlength=12)
        disagreement.append(len(col)**2-int(tally@tally))
    return query[int(np.argmax(disagreement))]


def layout(args):
    home,bank,i,ids,decks,indices,groups=args
    torch.set_num_threads(1)
    cell=int(ids[i]%1000000//10000);k=int(ids[i]%10000)
    dest=home/f'quantity-sign-{bank}'
    a,b=np.array(PAIRS).T
    # Only the experiment scheduler and end-of-test audit consult exact specifications.
    semantics=np.stack([exact(p,a,b) for p in PROGRAMS])
    matrices=[]
    for s in (0,1):
        cal,left,right,out=[decks[ix,s] for ix in indices]
        calc=factory(home,s,'difference')
        pred=predictions(calc,np.tile(cal,(len(a),1)),left[a-1],right[b-1])
        delta=abs(pred[:,:,None]-out[None,None,:]);near=delta==delta.min(2,keepdims=True)
        matrices.append(np.where(near.sum(2)==1,near.argmax(2)+1,-1).T)
    rng=np.random.default_rng([bank,i,55])
    result=np.zeros((len(groups),2,3,3));failures=np.zeros((len(groups),2),bool)
    logs=[];sample=None
    try:world=TileScene(home,bank,cell,k)
    except ValueError:return result,np.ones_like(failures),np.zeros(2,int),0,logs
    for g,rule in enumerate(groups):
        menu=sorted(rule['worked']+rule['query']);support=rng.choice(menu,3,replace=False).tolist()
        query=sorted(set(menu)-set(support))
        program=PROGRAMS[rule['target']]
        outcomes={};input_ok={};actual={};reveal_order=[]
        def reveal(q,record=False):
            if q in outcomes:return None
            x,y=PAIRS[q]
            srng=np.random.default_rng([bank,i,g,q])
            inp,end,frames,inventory=world.demonstrate(program,x,y,srng,record)
            outcomes[q]=end
            input_ok[q]=(inp==[x,y]).all(1)
            actual[q]=inventory
            reveal_order.append(q)
            return frames
        for q in support:reveal(q)
        masks=[];active=[];random=[]
        for s,m in enumerate(matrices):
            alive=np.ones(len(m),bool)
            for q in support:alive&=m[:,q]==outcomes[q][s]
            masks.append(alive)
            decision=propose(m[alive],query)
            active.append(decision)
            random.append(int(rng.choice(query)) if decision is not None else None)
        # Both policies and both seeds have now committed. The requested movies do not exist yet.
        assert reveal_order==support
        for s,q in enumerate(active+random):
            if q is None:continue
            record=sample is None and k==0 and s==0 and q not in outcomes
            frames=reveal(q,record)
            if record and frames is not None:
                sample=dict(frames=frames,question=PAIRS[q],support=np.array(PAIRS)[support],program=program)
        requests=list(reveal_order)
        for q in query:reveal(q)
        # Ground-truth arithmetic is used here exclusively to audit the teacher's
        # actions and to score the answer-card addresses against the real final stock.
        if any(semantics[rule['target'],q]!=actual[q] for q in menu):
            raise ValueError('physical actions disagree with the rule definition')
        truth=np.array([actual[q] for q in query])
        for s,m in enumerate(matrices):
            failures[g,s]=not all(input_ok[q][s] for q in menu)
            if failures[g,s]:continue
            for j,choice in enumerate((None,active[s],random[s])):
                alive=masks[s].copy()
                if choice is not None:alive&=m[:,choice]==outcomes[choice][s]
                result[g,s,j]=consensus(m[alive][:,query],truth)
        logs.append([support,active,random,requests])
    if sample is not None:np.savez_compressed(dest/f'{ids[i]}-requested.npz',**sample)
    return result,failures,world.accurate,world.total,logs


@torch.inference_mode()
def run(home,bank):
    if bank==930 and not json.loads((home/'quantity-sign-928/physical.json').read_text())['qualified']:return
    spec=json.loads((home/'quantity-deep-rules/design.json').read_text())
    dest,ids,decks=material(home,bank);cells=ids%1000000//10000
    rng=np.random.default_rng(bank)
    ix=[[i,*[rng.choice(np.flatnonzero(cells==c)) for c in rng.permutation([j for j in range(4) if j!=cell])]] for i,cell in enumerate(cells)]
    with ProcessPoolExecutor(4) as pool:
        rows=list(pool.map(layout,[(home,bank,i,ids,decks,ix[i],spec['selected']) for i in range(len(ids))]))
    results,fail,correct,total,logs=zip(*rows)
    vals=np.array(results);v=vals.mean((0,1));pal=np.stack([vals[cells==c].mean((0,1)) for c in range(4)])
    precision=np.divide(v[:,:,2],v[:,:,1],out=np.zeros_like(v[:,:,2]),where=v[:,:,1]>0)
    pprec=np.divide(pal[...,2],pal[...,1],out=np.zeros_like(pal[...,2]),where=pal[...,1]>0)
    acc=np.sum(correct,0)/max(1,sum(total));error=np.mean(fail,(0,1))
    passed=bool((v[:,1,0]-v[:,2,0]).min()>=.05 and (pal[[1,3],:,1,0]-pal[[1,3],:,2,0]).min()>=.05
                and precision.min()>=.95 and pprec[[1,3]].min()>=.95 and acc.min()>=.95 and error.max()<=.01)
    d=dict(qualified=passed,methods=['stop at three','physical chosen fourth','physical random fourth'],fields=['resolved','coverage','correct coverage'],
           layouts=ids.tolist(),total_rollouts=int(sum(total)),context_failures=error.tolist(),observed_end_accuracy=acc.tolist(),
           summary=v.tolist(),precision=precision.tolist(),by_camera=pal.tolist(),contexts=len(ids)*len(spec['selected']))
    (dest/'physical.json').write_text(json.dumps(d,indent=2));(dest/'request-order.json').write_text(json.dumps(logs))
    np.savez_compressed(dest/'physical.npz',metrics=vals,failures=fail)
    print(bank,passed,v.round(4),acc,error,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path);p.add_argument('banks',type=int,nargs='+');args=p.parse_args()
    for bank in args.banks:run(args.home.resolve(),bank)
