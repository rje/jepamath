"""Apply matched demonstrations of two operations to the same two input cards."""
import argparse
from itertools import permutations
import json
from pathlib import Path

import numpy as np
import torch

from dense_motion.quantity_binary_exam import teach
from dense_motion.quantity_worked_fit import network

EXAMPLES=(((4,2,6),(4,2,2)),((2,2,4),(6,2,4)))
QUERIES=((4,2),(5,2),(6,2))
METHODS=('worked','shuffled association','ignore demo','ending only','always plus','always minus','supplied arithmetic','physical target stock')


def setup(home,bank):
    mem,labels,ids,_=teach(home/f'quantity-binary-{bank}',bank)
    cells=ids[:,0]%1000000//10000
    triplets=np.array([row for row in permutations(range(len(ids)),4) if len(set(cells[list(row)]))==4])
    rng=np.random.default_rng(bank)
    # Each role has an independently permuted seven-card vocabulary; look up the request's address.
    decks=[]
    for k,(parts,maps) in enumerate(zip(mem,labels)):
        roles=[]
        for role in (0,1):
            values=np.concatenate([parts[role][maps[role]],parts[2][maps[2][1:]]])
            order=rng.permutation(7)
            roles.append((values[np.argsort(order)],order))
        decks.append(roles)
    def retrieve(indices,role):
        return np.stack([decks[i][role][0][decks[i][role][1]] for i in indices])
    # Sorted physical meanings are used to construct and score prompts. The learned network sees five scalars.
    return triplets, [retrieve(triplets[:,j],role) for j,role in enumerate((0,0,1,0))]


@torch.inference_mode()
def examine(home,bank,data=None,dest=None):
    torch.set_num_threads(1)
    target=home/'quantity-worked-operation'
    triplets,(demo,left,right,answers)=data if data is not None else setup(home,bank)
    rng=np.random.default_rng(bank+3)
    swapped=rng.integers(0,2,len(triplets))
    hits=np.empty((len(triplets),2,3,2,2,len(METHODS)))
    for seed in (0,1):
        nets=[]
        for arm in (0,1):
            z=torch.load(target/'results'/f'{seed}-{arm}.pt',weights_only=True,map_location='cpu')
            net=network().eval();net.load_state_dict(z['net'])
            nets.append((net,z['mean'],z['std']))
        for qi,(x,y) in enumerate(QUERIES):
            a=left[:,x-2,seed];b=right[:,y-2,seed]
            for pi,examples in enumerate(EXAMPLES):
                worked=np.stack([demo[:,np.array(e)-2,seed] for e in examples],axis=1)
                # Associate the pair of glyphs with demonstrations independently per problem.
                addressed=worked[np.arange(len(worked))[:,None],swapped[:,None]^np.arange(2)]
                for meaning in (0,1):
                    glyph=swapped^meaning
                    teach_values=addressed[np.arange(len(worked)),glyph]
                    features=np.column_stack([teach_values,a,b])
                    expected=x+y if meaning==0 else x-y
                    preds=[]
                    for method,arm in ((0,0),(1,1),(2,0),(3,0)):
                        net,mean,std=nets[arm]
                        inp=torch.tensor((features-mean)/std,dtype=torch.float32)
                        if method==2:inp[:,:3]=0
                        if method==3:inp[:,:2]=0
                        preds.append(net(inp).squeeze(1).numpy()*std+mean)
                    preds.extend((a+b,a-b,a+b if meaning==0 else a-b,demo[:,expected-2,seed]))
                    d=abs(np.stack(preds,axis=1)[:,:,None]-answers[:,None,:,seed])
                    wins=d==d.min(-1,keepdims=True)
                    hits[:,seed,qi,pi,meaning]=wins[:,:,expected-2]/wins.sum(-1)
    accuracy=hits.mean(0);joint=hits.prod(axis=4).mean(0)
    avg=joint.mean(axis=(1,2));gain=avg[:,0]-avg[:,[1,4,5]].max(axis=1)
    good=bool((accuracy[...,0]>=.75).all() and (joint[...,0]>=.65).all() and (gain>=.20).all())
    if dest is None:dest=target/('development' if bank==766 else 'independent')
    dest.mkdir(exist_ok=True)
    d=dict(qualified=good,bank=bank,layouts=24,quadruples=len(triplets),methods=METHODS,queries=QUERIES,worked=EXAMPLES,
           axes='seed, query, worked-example pair, meaning (plus or minus), method',accuracy=accuracy.tolist(),
           joint_axes='seed, query, worked-example pair, method',joint=joint.tolist(),gain=gain.tolist())
    (dest/'decision.json').write_text(json.dumps(d,indent=2)+'\n')
    np.savez_compressed(dest/'comparisons.npz',lessons=triplets,glyph_assignment=swapped,hits=hits.astype('f'))
    print(bank,good,joint[...,0].tolist(),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path);p.add_argument('bank',type=int,choices=[766,768])
    a=p.parse_args();examine(a.home.resolve(),a.bank)
