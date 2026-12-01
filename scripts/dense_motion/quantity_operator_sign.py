"""Teach an operation glyph with a worked card example and reuse it on another sign."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from dense_motion.quantity_compose_shapes import prepare_lessons
from dense_motion.quantity_operator_fit import AffineUpdate


@torch.inference_mode()
def evaluate(home,stocks,bank,out):
    torch.set_num_threads(1)
    lessons,check=prepare_lessons(stocks,bank)
    (out/'lesson-check.json').write_text(json.dumps(check,indent=2)+'\n')
    if not check['qualified']:
        return False
    return evaluate_lessons(home, lessons, bank, out, lowest=2)


@torch.inference_mode()
def evaluate_lessons(home, lessons, bank, out, lowest, weights=None):
    torch.set_num_threads(1)
    weights=weights or home/'quantity-affine-operator/results'
    mem,cards,_,cells=lessons
    methods=('proper','shuffled','ignore_glyph','copy_query')
    hit=np.zeros((2,2,2,len(methods)))
    joint=np.zeros((2,2,len(methods)))
    rng=np.random.default_rng(bank+2)
    assignments=rng.integers(0,2,len(cells))
    for seed in (0,1):
        nets=[]
        for arm in methods[:2]:
            net=AffineUpdate().eval()
            net.load_state_dict(torch.load(weights/f'{seed}-{arm}.pt',weights_only=True,map_location='cpu'))
            nets.append(net)
        for lesson,lesson_cards in enumerate(cards):
            signs=torch.tensor(mem[lesson,:,seed],dtype=torch.float32)
            other=cells!=cells[lesson]
            candidates=mem[other,:,seed]
            for j,start in enumerate((lowest+1,lowest+2)):
                demo=2*lowest+3-start
                q=signs[lesson_cards[start-lowest]]
                a=signs[lesson_cards[demo-lowest]]
                taught=[signs[lesson_cards[demo+direction-lowest]] for direction in (-1,1)]
                for glyph in (0,1):
                    paired=[]
                    for swap in (0,1):
                        assignment=int(assignments[lesson])^swap
                        example_by_glyph=taught[::(-1 if assignment else 1)]
                        b=example_by_glyph[glyph]
                        correct_index=glyph^assignment
                        answer=cards[other,start+2*correct_index-1-lowest]
                        pred=torch.stack([net(a,b,q) for net in nets]+[nets[0](a,example_by_glyph[0],q),q]).numpy()
                        d=((pred[:,None,None]-candidates[None])**2).sum(-1)
                        wins=d==d.min(-1,keepdims=True)
                        credit=wins[:,np.arange(len(answer)),answer]/wins.sum(-1)
                        hit[seed,j,correct_index]+=credit.mean(1)/(len(cells)*2)
                        paired.append(credit)
                    joint[seed,j]+=(paired[0]*paired[1]).mean(1)/(len(cells)*2)
    qualified=bool(hit[...,0].min()>=.75 and joint[...,0].min()>=.65)
    result=dict(qualified=qualified,methods=methods,starting_quantities=[lowest+1,lowest+2],axes='seed, query starting quantity, direction (departure or arrival), method',accuracy=hit.tolist(),both_assignments=joint.tolist(),lessons=len(cells),base_assignment=assignments.tolist())
    (out/'scores.json').write_text(json.dumps(result,indent=2)+'\n')
    return qualified


def run(root):
    home=root.parent;dev=root/'development'
    dev.mkdir(parents=True,exist_ok=True)
    if not evaluate(home,home/'quantity-compose-lessons',714,dev):return
    fresh=home/'quantity-operation-sign-lessons'
    for module,args in [('quantity_operator_stocks',[fresh,718,8]),('quantity_operator_targets',[fresh])]:
        subprocess.run([sys.executable,'-m','dense_motion.'+module,*map(str,args)],check=True)
    confirm=root/'independent'
    confirm.mkdir(exist_ok=True)
    evaluate(home,fresh,718,confirm)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    run(p.parse_args().root.resolve())
