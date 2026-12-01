"""Read frozen update predictions along a reference direction measured from small-stock interventions."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from dense_motion.quantity_card_binding import balanced_weights,credit
from dense_motion.quantity_operator_fit import AffineUpdate
from dense_motion.quantity_range import prepare
from dense_motion.quantity_remove_one import evaluate as prepare_reduced


def physical_pairs(full,reduced):
    admission=json.loads((reduced/'admission.json').read_text())
    assert admission['qualified']
    ids=np.asarray(admission['ids']).flatten()
    results=[]
    for folder in (full,reduced):
        rows=[]
        for ident in ids:
            with np.load(folder/'features'/f'{ident}.npz') as z:rows.append(z['emb'][:,0])
        results.append(np.stack(rows))
    return ids,*results


@torch.inference_mode()
def measure(home,axis,full,reduced,out):
    torch.set_num_threads(1)
    ids,x,r=physical_pairs(full,reduced)
    if len(ids)<24:
        out.mkdir(parents=True,exist_ok=True)
        (out/'input-status.json').write_text(json.dumps(dict(qualified=False,reason='Incomplete set of registered query layouts',seen=len(ids)))+'\n')
        return False
    scale=(axis*axis).sum(-1)
    step=((x-r)*axis).sum(-1)/scale
    mem=(x[::2]+x[1::2]).reshape(-1,4,2,2,32).transpose(0,2,1,3,4).reshape(-1,4,2,32)/2
    cells=ids%1000000//10000
    names=('full_vector','physical_axis','supplied_analogy_axis','actual_card_axis','unchanged_axis')
    n=len(ids)//2
    hits=np.zeros((n,n,2,2,len(names),3))
    equality=np.zeros((n,n,4,2))
    displacement=np.zeros((len(ids),2,2,2))
    for s in (0,1):
        model=AffineUpdate().eval()
        model.load_state_dict(torch.load(home/'quantity-worked-format/results'/f'{s}-proper.pt',weights_only=True,map_location='cpu'))
        for i,original in enumerate(mem[:,:,s]):
            ix=np.flatnonzero(cells!=cells[i])
            cand=mem[ix,:,s]
            cross=(cand@axis[s])/scale[s]
            coordinate=original@axis[s]/scale[s]
            sim=credit(abs(coordinate[:,None,None]-cross),2)
            np.add.at(equality[i//2,:,:,s],ix//2,sim[np.arange(4),:,np.arange(4)].T/4)
            a=torch.tensor(original,dtype=torch.float32)
            for j in (1,2):
                d=3-j
                both=[]
                for direction in (-1,1):
                    pred=model(a[d],a[d+direction],a[j]).double().numpy()
                    y=pred@axis[s]/scale[s]
                    displacement[i,s,j-1,(direction+1)//2]=y-coordinate[j]
                    scalar=[y,coordinate[j]+coordinate[d+direction]-coordinate[d],coordinate[j+direction],coordinate[j]]
                    scores=[credit(((pred-cand)**2).sum(-1),1)[:,j+direction]]
                    scores.extend(credit(abs(v-cross),1)[:,j+direction] for v in scalar)
                    both.append(np.array(scores).T)
                vals=np.stack([*both,both[0]*both[1]],axis=-1)
                np.add.at(hits[i//2,:,s,j-1],ix//2,vals/4)
    valid=cells[::2,None]!=cells[None,::2]
    scores=hits[valid].mean(0);equal=equality[valid].mean(0)
    increase=(scores[:,:,1,:2]-scores[:,:,0,:2]).mean((1,2))
    rng=np.random.default_rng(740)
    weights=balanced_weights(cells[::2],rng)[:,:,None]*balanced_weights(cells[::2],rng)[:,None,:]*valid
    boot=np.tensordot(weights/weights.sum((1,2),keepdims=True),hits,axes=((1,2),(0,1)))
    checks=dict(equality=bool(equal.min()>=.75),learned=bool(scores[:,:,1,:2].min()>=.75 and scores[:,:,1,2].min()>=.65),
                gain=bool(increase.min()>=.05))
    out.mkdir(parents=True,exist_ok=True)
    z=dict(qualified=all(checks.values()),checks=checks,supplied_behavior=bool(scores[:,:,2,:2].min()>=.75 and scores[:,:,2,2].min()>=.65),
           methods=names,axes='seed, starting five or six, method, departure/arrival/both',scores=scores.tolist(),equality=equal.tolist(),
           interval=np.quantile(boot,[.025,.975],axis=0).tolist(),gain=increase.tolist(),layouts=len(ids),
           physical_step=step.reshape(-1,4,2,2).mean((0,2)).tolist(),predicted_step=displacement.mean(0).tolist())
    (out/'scores.json').write_text(json.dumps(z,indent=2)+'\n')
    return z['qualified']


def run(home):
    source_ids,full,reduced=physical_pairs(home/'quantity-successor-source',home/'quantity-successor-reduced')
    axis=(full-reduced).mean((0,1))
    assert len(source_ids)==96 and np.all(np.isfinite(axis)) and np.all(np.linalg.norm(axis,axis=-1)>0)
    root=home/'quantity-physical-axis';root.mkdir(exist_ok=True)
    np.savez_compressed(root/'reference.npz',source_ids=source_ids,axis=axis)
    passed=measure(home,axis,home/'quantity-range-wider',home/'quantity-remove-one',root/'development')
    src=json.loads((home/'quantity-worked-format/development/scores.json').read_text())
    z=json.loads((root/'development/scores.json').read_text())
    np.testing.assert_allclose(np.array(z['scores'])[:,:,0,:2],np.array(src['accuracy'])[...,0],atol=1e-8)
    if passed:
        original=home/'quantity-axis-confirm-full';shrink=home/'quantity-axis-confirm-reduced'
        prepare(original,740)
        from dense_motion.quantity_range_score import score
        score(original,740,include_operator=False)
        if not (original/'perception.json').exists() or not json.loads((original/'perception.json').read_text())['qualified']:return
        prepare_reduced(original,shrink)
        if (shrink/'admission.json').exists() and json.loads((shrink/'admission.json').read_text())['qualified']:
            measure(home,axis,original,shrink,root/'independent')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path)
    run(p.parse_args().home.resolve())
