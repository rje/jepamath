"""Compare asking one informative question to a random fourth worked example."""
import argparse
import itertools
import json
from pathlib import Path
import numpy as np
import torch
from dense_motion.quantity_deep_rules import PAIRS,PROGRAMS,exact,predictions
from dense_motion.quantity_reversible_rules import factory
from dense_motion.quantity_rule_exam import material

FIELDS=['resolved','answer_coverage','correct_coverage']
METHODS=['three ordinary examples','chosen fourth','random fourth']


def consensus(rows,truth):
    if not len(rows):return np.zeros(3)
    given=(rows[0]>0)&(rows==rows[0]).all(0)
    correct=given&(rows[0]==truth)
    return np.array([correct.all(),given.mean(),correct.mean()])


def trial(matrix,observed,support,query):
    matches=(matrix[:,support]==observed[support]).all(1)
    patterns=np.unique(matrix[matches][:,query],axis=0)
    target=observed[query]
    before=consensus(patterns,target)
    if len(patterns)<2:
        return np.stack([before]*3),False,None
    # Candidate predictions only. The selected question is fixed before consulting its answer.
    scores=[]
    for col in patterns.T:
        counts=np.bincount(col+1,minlength=12)
        scores.append(len(col)**2-int(counts@counts))
    best=int(np.argmax(scores))
    after=[consensus(patterns[patterns[:,j]==target[j]],target) for j in range(len(query))]
    note=None
    if before[0]==0 and after[best][0]==1:
        note=dict(worked=support,asked=query[best],patterns_before=len(patterns),remaining=len(query),
                  predictions=sorted(set(patterns[:,best].tolist())),answer=int(target[best]))
    return np.stack([before,after[best],np.mean(after,axis=0)]),True,note


def audit(matrix,truth,groups):
    rules=[];counts=[];examples=[]
    for group in groups:
        valid=sorted(group['worked']+group['query'])
        target=truth[group['target']]
        rows=[];asked=[];example=None
        for sup in itertools.combinations(valid,3):
            query=sorted(set(valid)-set(sup))
            metrics,ask,note=trial(matrix,target,list(sup),query)
            rows.append(metrics);asked.append(ask)
            if example is None and note:example=note
        rules.append(np.mean(rows,0));counts.append(float(np.mean(asked)))
        examples.append(example)
    return np.array(rules),np.array(counts),examples


def pack(rules,asks):
    v=rules.mean(0)
    return dict(methods=METHODS,fields=FIELDS,summary=v.tolist(),precision=np.divide(v[:,2],v[:,1],out=np.zeros(3),where=v[:,1]>0).tolist(),
                asked=float(asks.mean()),per_rule=rules.tolist())


@torch.inference_mode()
def run(home,bank=None):
    spec=json.loads((home/'quantity-deep-rules/design.json').read_text());groups=spec['selected']
    a,b=np.array(PAIRS).T;ideal=np.stack([exact(p,a,b) for p in PROGRAMS])
    root=home/'quantity-ask-example';root.mkdir(exist_ok=True)
    if bank is None:
        v,ask,examples=audit(ideal,ideal,groups)
        d=pack(v,ask);d['examples']=examples
        (root/'ideal.json').write_text(json.dumps(d,indent=2));print('ideal',d['summary']);return
    if not json.loads((home/'quantity-sign-922/conservation.json').read_text())['qualified']:return
    if bank==926 and not json.loads((home/'quantity-sign-924/ask.json').read_text())['qualified']:return
    dest,ids,decks=material(home,bank);cells=ids%1000000//10000
    rng=np.random.default_rng(bank)
    placement=np.array([[i,*[rng.choice(np.flatnonzero(cells==c)) for c in rng.permutation([q for q in range(4) if q!=cell])]] for i,cell in enumerate(cells)])
    cache={};rows=[];pals=[];examples=[]
    for seed in (0,1):
        cal,left,right,out=(decks[ix,seed] for ix in placement.T)
        calc=factory(home,seed,'difference');x,y=np.array(PAIRS).T
        pred=predictions(calc,np.repeat(cal,len(x),0),left[:,x-1].ravel(),right[:,y-1].ravel()).reshape(len(ids),len(x),-1)
        gap=abs(pred[:,:,:,None]-out[:,None,None,:])
        near=gap==gap.min(-1,keepdims=True)
        table=np.where(near.sum(-1)==1,near.argmax(-1)+1,-1).transpose(0,2,1)
        scored=[];asks=[]
        for i,matrix in enumerate(table):
            # Outcomes come from filmed cards. The whole-board audit prevents equating
            # a wrong numerical reading with the correct answer-card address.
            if not np.array_equal(out[i],np.arange(1,11)) or not (decks[placement[i],seed]>0).all():
                raise ValueError('A noncanonical card bank needs explicit observed-label accounting')
            observed=np.where(ideal>0,out[i][np.maximum(0,ideal-1)],-1)
            key=(matrix.tobytes(),observed.tobytes())
            if key not in cache:
                cache[key]=audit(matrix,observed,groups)
            v,ask,eg=cache[key];scored.append(v);asks.append(ask)
            if i==0:examples.append(eg)
        scored=np.array(scored);asks=np.array(asks)
        rows.append(pack(scored.mean(0),asks.mean(0)))
        pals.append([pack(scored[cells==c].mean(0),asks[cells==c].mean(0))['summary'] for c in range(4)])
    v=np.array([row['summary'] for row in rows]);p=np.array(pals)
    passed=bool(min(min(r['precision']) for r in rows)>=.95 and (v[:,1,0]-v[:,2,0]).min()>=.05 and
                (p[:,[1,3],1,0]-p[:,[1,3],2,0]).min()>=.05 and (v[:,1,0]-v[:,0,0]).min()>0)
    d=dict(qualified=passed,seeds=rows,by_camera=pals,examples=examples,layouts=ids.tolist(),unique_prediction_tables=len(cache))
    (dest/'ask.json').write_text(json.dumps(d,indent=2))
    print(bank,passed,v.round(4),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path);p.add_argument('banks',type=int,nargs='*');args=p.parse_args()
    if not args.banks:run(args.home.resolve())
    for bank in args.banks:run(args.home.resolve(),bank)
