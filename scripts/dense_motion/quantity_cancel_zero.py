"""Infer three physical cancellation rules and carry a visible empty result into addition."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import itertools
import json
from pathlib import Path
import numpy as np
import torch
from dense_motion.quantity_conditional_exam import GRID,change_shapes,read_net,relation
from dense_motion.quantity_conserved_match import model,values
from dense_motion.quantity_physical_question import TileScene
from dense_motion.quantity_product_transfer import addition
from dense_motion.quantity_rule_exam import material

SUP=[GRID.index(q) for q in ((2,5),(5,2),(3,3))]
METHODS=['learned branch','raw-input branch','shuffled relation','unconditional','empty unavailable']


@torch.inference_mode()
def films(args):
    home,bank,c,k=args
    torch.set_num_threads(1)
    world=TileScene(home,bank,c,k)
    if k%2:change_shapes(world)
    rng=np.random.default_rng([bank,c,k,942]);dest=home/f'quantity-sign-{bank}'
    sites=np.arange(1,11)
    stock=rng.choice(sites,int(rng.integers(2,8)),replace=False).tolist()
    empty_movie=[world.picture(stock)]
    while stock:
        stock.pop();empty_movie.append(world.picture(stock))
    zero=world.read(empty_movie[-1])
    samples={'empty':np.stack(empty_movie)} if k==0 else {}
    rows=[];truth=[]
    for a,b in GRID:
        left=rng.choice(sites,a,replace=False).tolist();right=rng.choice(sites,b,replace=False).tolist()
        start=np.stack([world.read(world.picture(q)) for q in (left,right)],1)
        collect=k==0 and (a,b) in ((5,5),(8,6),(6,8))
        strip=[np.concatenate((world.picture(left),world.picture(right)),1)] if collect else []
        while left and right:
            left.pop(int(rng.integers(len(left))));right.pop(int(rng.integers(len(right))))
            if collect:strip.append(np.concatenate((world.picture(left),world.picture(right)),1))
        endings=[];ledger=[]
        for t,source in enumerate((left,right,left+right)):
            free=rng.permutation(sites).tolist()
            display=[free.pop() for _ in source];first=world.picture(display)
            n=len(display);display.append(free.pop());final=world.picture(display)
            endings.append(np.stack((world.read(first),world.read(final)),1));ledger.append([n,len(display)])
            if collect:samples[f'{a}-{b}-{t}']=np.stack([first,final])
        if collect:samples[f'{a}-{b}-pair']=np.stack(strip)
        rows.append((start,endings));truth.append(ledger)
    if samples:np.savez_compressed(dest/f'{c}-zero.npz',**samples)
    start,end=zip(*rows)
    return zero,start,end,truth


def nearest(v,deck):
    delta=abs(v[...,None]-deck)
    hit=delta==delta.min(-1,keepdims=True)
    return np.where((hit.sum(-1)==1)&np.isfinite(v),hit.argmax(-1),-1)


def exam(home,bank):
    if bank==944 and not json.loads((home/'quantity-sign-942/zero.json').read_text())['qualified']:return
    dest,ids,decks=material(home,bank);cells=ids%1000000//10000
    with ProcessPoolExecutor(4) as pool:rows=list(pool.map(films,[(home,bank,c,k) for c in range(4) for k in range(6)]))
    zero,input_reads,end,physical=map(np.array,zip(*rows))
    # end[layout, query, rule, seed, stage] contains only camera readings.
    eval_index=np.array([i for i in range(100) if i not in SUP]);grid=np.array(GRID)
    hit=np.zeros((len(ids),2,len(METHODS),100,3,2),bool)
    rng=np.random.default_rng(bank);sizes=[]
    for s in (0,1):
        with np.load(home/'quantity-binary-addition/results/binary.npz') as z:w=z['weights'][s,0]
        net=model('difference').eval()
        net.load_state_dict(torch.load(home/'quantity-conserved-match/results'/f'{s}-difference.pt',map_location='cpu',weights_only=True))
        heads=[read_net(home,s,arm) for arm in ('difference','raw','shuffled')]
        seed_sizes=[]
        for i in range(len(ids)):
            j,k,l=[rng.choice(np.flatnonzero(cells==u)) for u in rng.permutation([u for u in range(4) if u!=cells[i]])]
            cal=np.r_[zero[j,s],decks[j,s]];order=rng.permutation(11);answers=np.r_[zero[k,s],decks[k,s]][order]
            x,y=input_reads[i,:,s].T
            def subtract(whole,removed):
                proposals=addition(w,cal[None,:],removed[:,None])
                v=values(net,'difference',torch.tensor(proposals,dtype=torch.float32),torch.tensor(whole[:,None],dtype=torch.float32)).detach().numpy()
                best=v==v.max(1,keepdims=True);index=best.argmax(1)
                ok=(best.sum(1)==1)&(abs(proposals[np.arange(len(x)),index]-whole)<.5)
                return np.where(ok,cal[index],-1)
            basic=np.stack((x,y,np.full_like(x,zero[j,s]),subtract(x,y),subtract(y,x)),1)
            modes=[]
            programs=np.array(list(itertools.product(range(5),repeat=3)))
            for arm,head in zip(('difference','raw','shuffled'),heads):
                rel=relation(head,arm,np.stack((x,y),1))
                chosen=programs[:,np.maximum(0,rel)]
                modes.append(np.where(rel>=0,basic[np.arange(len(x)),chosen],-1))
            modes.extend((basic.T,modes[0]))
            counts=[]
            for m,table in enumerate(modes):
                per_rule=[]
                for r in range(3):
                    compatible=table[(table[:,SUP]==end[i,SUP,r,s,0]).all(1)]
                    per_rule.append(len(compatible))
                    if not len(compatible):continue
                    pred=compatible[0]
                    ok=(compatible==pred[None]).all(0)&(pred>=0)
                    if m==4:ok&=pred!=zero[j,s]
                    for stage,v in enumerate((pred,addition(w,pred,decks[l,s,0]))):
                        adr=nearest(v,answers)
                        decoded=order[adr]
                        hit[i,s,m,:,r,stage]=ok&(adr>=0)&(decoded==physical[i,:,r,stage])
                counts.append(per_rule)
            seed_sizes.append(counts)
        sizes.append(seed_sizes)
    masks={'all':np.isin(np.arange(100),eval_index),'held':np.arange(100)>=25}
    x,y=grid.T
    for label,mask in [('left smaller',x<y),('right smaller',x>y),('equal',x==y)]:masks[label]=masks['held']&mask
    scores={};rules={}
    for label,mask in masks.items():
        scores[label]=hit[:,:,:,mask].all(4).mean((0,3)).tolist()
        rules[label]=hit[:,:,:,mask].mean((0,3)).tolist()
    v=np.array(scores['all'])
    passed=bool(min(np.asarray(scores[label])[:,0,:].min() for label in masks)>=.95 and
                min(np.asarray(rules[label])[:,0].min() for label in masks)>=.95 and
                (v[:,0]-np.maximum(v[:,2],v[:,3])).min()>=.25)
    observed=end==physical[:,:,:,None,:]
    d=dict(qualified=passed,methods=METHODS,grid=GRID,worked=SUP,layouts=ids.tolist(),joint_axes='seed, method, before/after adding one',joint=scores,
          rule_axes='seed, method, left/right/both leftovers, before/after',individual=rules,
          zero_read=zero.tolist(),input_accuracy=(input_reads==grid[None,:,None,:]).mean((0,1,3)).tolist(),
          end_accuracy=observed.mean((0,1,2)).tolist(),first_compatible=np.array(sizes)[:,0].tolist())
    (dest/'zero.json').write_text(json.dumps(d,indent=2));np.savez_compressed(dest/'zero.npz',hit=hit,physical=physical,read=end)
    print(bank,passed,v.round(3),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path);p.add_argument('banks',type=int,nargs='+');args=p.parse_args()
    with torch.inference_mode():
        for bank in args.banks:exam(args.home.resolve(),bank)
