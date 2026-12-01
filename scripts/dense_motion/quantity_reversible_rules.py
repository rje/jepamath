"""Check learned inverse-addition and shorter repeated addition on fresh rule exams."""
import argparse
import itertools
import json
from pathlib import Path
import numpy as np
import torch

from dense_motion.quantity_deep_rules import run
from dense_motion.quantity_product_transfer import addition
from dense_motion.quantity_rule_exam import material
from dense_motion.quantity_sign_compare import logits
from dense_motion.quantity_sign_exam import compare_heads
from dense_motion.quantity_three_signs import frozen_operations

ARMS=('original','inverse','ordered','combined')


def factory(home,seed,arm):
    base=frozen_operations(home,seed)
    with np.load(home/'quantity-binary-addition/results/binary.npz') as z:
        weights=z['weights'][seed,0]
    comparator=compare_heads(home/'quantity-sign-compare',seed,'shared-risk')[0]
    def calc(cal,left,right):
        v=base(cal,left,right)
        if arm in ('inverse','combined'):
            predicted=addition(weights,cal,right[:,None])
            observed=torch.tensor(np.column_stack([left]*3),dtype=torch.float32)
            score=logits(comparator,'shared-risk',observed,torch.tensor(predicted,dtype=torch.float32)).numpy()
            valid=((score==score.max(1,keepdims=True)).sum(1)==1)&(left>right)
            v[:,1]=np.where(valid,cal[np.arange(len(cal)),score.argmax(1)],np.nan)
        if arm in ('ordered','combined'):
            v[:,2]=base(cal,np.minimum(left,right),np.maximum(left,right))[:,2]
        return v
    return calc


@torch.inference_mode()
def exam(home,bank):
    if bank==916 and not json.loads((home/'quantity-sign-914/reversible.json').read_text())['qualified']:return
    dest,ids,decks=material(home,bank)
    all_results={};acc={};bits={}
    for arm in ARMS:
        def make(h,s):return factory(h,s,arm)
        all_results[arm]=run(home,bank,make,arm)
        arm_acc=[];arm_bits=[]
        for s in (0,1):
            calc=make(home,s)
            pairs=np.array(list(itertools.product(range(1,11),repeat=2)));x,y=pairs.T
            # Each layout draws an independent card source for each role.
            a=decks[:,s,x-1];b=np.roll(decks[:,s],6,0)[:,y-1]
            cal=np.repeat(np.roll(decks[:,s],12,0),len(x),0)
            out=np.repeat(np.roll(decks[:,s],18,0),len(x),0)
            pred=calc(cal,a.ravel(),b.ravel())
            summary=[];correct=[]
            for op,target in [(1,x-y),(2,x*y)]:
                valid=(target>0)&(target<=10)
                diff=abs(pred[:,op,None]-out)
                near=diff==diff.min(1,keepdims=True)
                hit=(near.sum(1)==1)&(near.argmax(1)+1==np.tile(target,len(ids)))
                grid=hit.reshape(len(ids),len(x))[:,valid]
                summary.append(grid.mean())
                correct.append(grid)
            arm_acc.append(summary);arm_bits.append(correct)
        acc[arm]=np.array(arm_acc).tolist();bits[arm]=arm_bits
    first=np.array(all_results['original']['complete']);comb=all_results['combined'];v=np.array(comb['complete'])
    pal=np.array(comb['by_camera'])
    regress=sum(np.sum(old&~new) for s in (0,1) for old,new in zip(bits['original'][s],bits['combined'][s]))
    qualified=bool(v[:,0].min()>=.90 and pal[:,[1,3],0].min()>=.90 and (v[:,0]-first[:,0]).min()>=.10 and
                   (v[:,0]-np.maximum(v[:,1],v[:,5])).min()>=.25 and regress==0)
    d=dict(qualified=qualified,primitive_accuracy=acc,newly_incorrect_layout_pairs=int(regress),layouts=ids.tolist(),
           complete={arm:r['complete'] for arm,r in all_results.items()})
    (dest/'reversible.json').write_text(json.dumps(d,indent=2));print('strategies',bank,qualified,acc,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path);p.add_argument('banks',type=int,nargs='+');args=p.parse_args()
    for bank in args.banks:exam(args.home.resolve(),bank)
