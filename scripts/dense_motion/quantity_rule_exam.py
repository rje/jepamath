"""Evaluate two held arithmetic rules without searching candidate programs at inference."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np
import torch
from dense_motion.quantity_hidden_rule import WORKED, PROGRAMS, answers, calls
from dense_motion.quantity_rule_fit import Controller, choices
from dense_motion.quantity_three_signs import frozen_operations, one


def material(home, bank):
    dest = home/f'quantity-sign-{bank}'
    dest.mkdir(exist_ok=True)
    path = dest/'material.npz'
    if not path.exists():
        with ProcessPoolExecutor(4) as pool:
            rows = list(pool.map(one,[(home,c,k,bank) for c in range(4) for k in range(6)]))
        ids,_,decks = map(np.array,zip(*rows))
        np.savez_compressed(path,ids=ids,decks=decks)
    with np.load(path) as z:
        return dest,z['ids'],z['decks']


@torch.inference_mode()
def exam(home,bank):
    exposure = bank in (898,900)
    prior = None
    if bank==900:
        prior = json.loads((home/'quantity-sign-898/decision.json').read_text())['arm_pass']
        if not any(prior.values()):
            return
    if bank==894 and not json.loads((home/'quantity-sign-892/decision.json').read_text())['qualified']:
        return
    dest,ids,decks = material(home,bank)
    queries = json.loads((home/'quantity-hidden-rule/pilot.json').read_text())['queries']
    cset = ids%1000000//10000
    rng = np.random.default_rng(bank)
    indices = np.array([[i,*[rng.choice(np.flatnonzero(cset==z)) for z in rng.permutation([c for c in range(4) if c!=cell])]]
                       for i,cell in enumerate(cset)])
    joint,selected,individual,responses = [],[],[],[]
    arms = ('neither','left','right','both') if exposure else ('worked','shuffled')
    root = home/('quantity-rule-exposure' if exposure else 'quantity-rule-small')
    for s in (0,1):
        cal,left,right,out = [decks[ix,s] for ix in indices.T]
        calc = frozen_operations(home,s)
        worked = []
        err = np.zeros((len(ids),2,18))
        for a,b in WORKED:
            x,y = left[:,a-1],right[:,b-1]
            outcomes = out[:,answers(a,b)-1]
            worked.append(np.stack((np.stack((x,x),1),np.stack((y,y),1),outcomes),-1))
            err += (calls(calc,cal,x,y)[:,None]-outcomes[:,:,None])**2
        pair = np.stack(worked,2)
        weights = []
        arm_choices = []
        for arm in arms:
            m=Controller().eval()
            m.load_state_dict(torch.load(root/'results'/f'{s}-{arm}.pt',map_location='cpu',weights_only=True))
            picked=choices(m(torch.tensor(pair.reshape(-1,2,3),dtype=torch.float32))).reshape(-1,2).numpy()
            arm_choices.append(picked)
            weights.append(np.eye(18)[picked])
        err=np.where(np.isfinite(err),err,np.inf)
        best=(err==err.min(-1,keepdims=True)) & np.isfinite(err)
        weights.append(best/np.maximum(1,best.sum(-1,keepdims=True)))
        # This final control supplies the hidden program, also isolating execution.
        weights.append(np.tile(np.eye(18)[[0,1]][None],(len(ids),1,1)))
        qrows,oprows,ansrows=[],[],[]
        for a,b in queries:
            x,y = left[:,a-1],right[:,b-1]
            pred = calls(calc,cal,x,y)
            dist=abs(pred[:,:,None]-out[:,None])
            win=(dist==dist.min(-1,keepdims=True)).astype(float)
            win/=np.maximum(1,win.sum(-1,keepdims=True))
            h=win[:,:,answers(a,b)-1].transpose(0,2,1)
            valid=((x>0)&(y>0)&(cal>0).all(1)&(out>0).all(1))[:,None] & (pair>0).all((2,3))
            unit = np.stack([(w*h).sum(-1)*valid for w in weights],-1)
            qrows.append(unit.prod(1));oprows.append(unit)
            ansrows.append(pred[np.arange(len(ids))[:,None],arm_choices[0]])
        joint.append(np.stack(qrows,1));individual.append(np.stack(oprows,1));selected.append(arm_choices);responses.append(ansrows)
    h=np.array(joint);v=h.mean(1);pal=np.stack([h[:,cset==c].mean(1) for c in range(4)],1)
    # The first two slots in the generic factorization are ++ with left or right reuse.
    decisions=np.array(selected)
    if exposure:
        passed = {arm: bool(v[...,[i,-2,-1]].min()>=.75 and pal[:,[1,3]][...,[i,-2,-1]].min()>=.75
                            and (v[...,i]-v[...,0]).min()>=.25 and (prior is None or prior[arm]))
                  for i,arm in enumerate(arms) if i}
        qualified = passed['left'] and passed['right']
    else:
        passed = {}
        qualified = bool(v[...,[0,2]].min()>=.75 and pal[:,[1,3]][...,[0,2]].min()>=.75 and (v[...,0]-v[...,1]).min()>=.25)
    d=dict(qualified=qualified,arm_pass=passed,
           queries=queries,layout_ids=ids.tolist(),methods=[*(arms if exposure else ('learned','shuffled')),'supplied search','given program'],
           axes='seed, query, method',joint=v.tolist(),by_camera=pal.tolist(),by_rule=np.array(individual).mean(1).tolist(),
           programs=PROGRAMS,choice_counts=[[[np.bincount(decisions[s,arm,:,r],minlength=18).tolist() for r in range(2)] for arm in range(len(arms))] for s in (0,1)],
           first_layout_outputs=np.where(np.isfinite(np.array(responses)[:,:,0]),np.array(responses)[:,:,0],-1).tolist())
    np.savez_compressed(dest/'scores.npz',joint=h,individual=individual,selected=selected,responses=responses)
    (dest/'decision.json').write_text(json.dumps(d,indent=2))
    print(bank,d['qualified'],v.min(1),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path);p.add_argument('banks',type=int,nargs='+')
    args=p.parse_args()
    for bank in args.banks:exam(args.home.resolve(),bank)
