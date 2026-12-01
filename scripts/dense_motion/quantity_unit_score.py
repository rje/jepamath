"""Substitute a physically estimated unit into the frozen, exact-code arithmetic head."""
import argparse
import json
from pathlib import Path
import numpy as np

from dense_motion.quantity_exact_code import lessons
from dense_motion.quantity_curriculum_score import extended
from dense_motion.quantity_operator_sign import evaluate_lessons
from dense_motion.quantity_range import prepare
from dense_motion.quantity_range_score import score
from dense_motion.quantity_remove_one import evaluate as prepare_reduced
from dense_motion.quantity_unit_code import collect


def evaluate(root,full,reduced,out):
    out.mkdir(parents=True,exist_ok=True)
    admitted=json.loads((reduced/'admission.json').read_text())
    if not admitted['qualified']:return False
    ids,all_full,all_reduced=collect(full,reduced)
    # Equal camera weights for both the equality and operator comparisons.
    cell=(ids%1000000)//10000;per=min((cell==c).sum() for c in range(4))
    ix=np.concatenate([np.flatnonzero(cell==c)[:per] for c in range(4)])
    ids=ids[ix];observed=all_full[ix];remainder=all_reduced[ix]
    bank=int(ids[0]//1000000)
    with np.load(root/'results/unit.npz') as z:w=z['w']
    baseline=out/'visual_reference'
    (baseline/'features').mkdir(parents=True,exist_ok=True)
    (baseline/'admission.json').write_text(json.dumps(dict(qualified=True,selected=ids.tolist())))
    counts=[]
    for ident in ids:
        file=full/'features'/f'{ident}.npz'
        with np.load(file) as src:counts.append(src['counts'][:,0])
        link=baseline/'features'/file.name
        if not link.exists():link.symlink_to(file.resolve())
    score(baseline,bank,include_operator=False)
    extended(root.parent/'quantity-worked-format',baseline,bank,baseline/'operator',require_gain=False)
    tally=out/'explicit_tally';tally.mkdir(exist_ok=True)
    evaluate_lessons(root.parent,lessons(ids,np.array(counts),bank),bank,tally,4,root.parent/'quantity-exact-code/results')
    acts=[];perception=[];metrics=[]
    for m,arm in enumerate(('removal','shuffled_removal')):
        folder=out/arm
        (folder/'features').mkdir(parents=True,exist_ok=True)
        (folder/'admission.json').write_text(json.dumps(dict(qualified=True,selected=ids.tolist())))
        number=np.einsum('litsf,sf->lits',observed,w[:,:,m])
        after=np.einsum('litsf,sf->lits',remainder,w[:,:,m])
        error=abs(number-(4+np.arange(8)//2)[None,:,None,None])
        gap=abs(number-after-1)
        metrics.append(dict(per_quantity_mae=error.reshape(-1,4,2,2,2).mean((0,2,3)).tolist(),count_mae=error.mean((0,1,2)).tolist(),
                            nearest_count=(error<.5).mean((0,1,2)).tolist(),
                            removal_mae=gap.mean((0,1,2)).tolist(),removal_median=np.median(gap,axis=(0,1,2)).tolist()))
        for i,ident in enumerate(ids):
            with np.load(full/'features'/f'{ident}.npz') as src:
                np.savez_compressed(folder/'features'/f'{ident}.npz',emb=np.repeat(number[i,...,None],32,axis=-1),
                                    area=src['area'],counts=src['counts'])
        score(folder,bank,include_operator=False)
        per_result=json.loads((folder/'perception.json').read_text())
        (folder/'operator').mkdir(exist_ok=True)
        evaluate_lessons(root.parent,lessons(ids,number[:,:,0],bank),bank,folder/'operator',4,root.parent/'quantity-exact-code/results')
        op=json.loads((folder/'operator/scores.json').read_text())
        acts.append(op);perception.append(per_result)
    joint_gain=np.array(acts[0]['both_assignments'])[...,0]-np.array(acts[1]['both_assignments'])[...,0]
    # The preregistered substitution check uses sign equality and area-disagreement.
    # The individual photographed-stock four-way scores are also reported in full.
    gate=perception[0]['checks']
    checks=dict(sign=gate['sign'],area=gate['area_disagreement'] and gate['area_coverage'],operator=acts[0]['qualified'],
                over_randomized_units=bool((joint_gain>=.20).all()))
    result=dict(qualified=all(checks.values()),checks=checks,joint_gain=joint_gain.tolist(),
                code_errors=metrics,arms=['removal','shuffled_removal'],layouts=len(ids))
    (out/'decision.json').write_text(json.dumps(result,indent=2)+'\n')
    return result['qualified']


def run(root):
    home=root.parent
    if evaluate(root,home/'quantity-range-wider',home/'quantity-remove-one',root/'development'):
        full=home/'quantity-unit-confirm-full';less=home/'quantity-unit-confirm-reduced'
        prepare(full,744)
        if json.loads((full/'admission.json').read_text())['qualified']:
            prepare_reduced(full,less)
            evaluate(root,full,less,root/'independent')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path)
    run(p.parse_args().root.resolve())
