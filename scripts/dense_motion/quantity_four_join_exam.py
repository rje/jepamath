"""Score all four-film teaching panels on independent banks without model selection."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch
from dense_motion.quantity_balance_exam import score_code
from dense_motion.quantity_path_exam import run_arm
from dense_motion.quantity_print_exam import net
from dense_motion.quantity_signed_print_exam import addresses,dictionary,printed

ARMS=('conservation','direct_four','direct_extra')


def fitted(home):
    rows=json.loads((home/'quantity-four-joins/results/fit.json').read_text())['rows']
    assert [(r['seed'],r['arm']) for r in rows]==[(s,a) for s in range(4) for a in ARMS]
    return [(np.array(r['weights'])/5,np.array(r['coef'])) for r in rows]


def physical(models,tray,bank):
    rng=np.random.default_rng([bank,950])
    refs=np.array([rng.choice([j for j in range(24) if j//6!=i//6]) for i in range(24)])
    out=[]
    for j,(weights,coefs) in enumerate(models):
        rows=[]
        for w,c in zip(weights,coefs):
            eq,join=score_code(lambda x:x@w,c,tray,(j//3)%2,refs)
            rows.append([eq.mean(),join.mean(),(eq.all(1)&join.all(1)).mean()])
        out.append(rows)
    return np.array(out).reshape(4,3,24,3)


@torch.inference_mode()
def board(args):
    home,bank,idx,sequence=args
    torch.set_num_threads(1);rng=np.random.default_rng(sequence)
    with np.load(home/f'quantity-sign-{bank}/path-camera.npz') as z:ranks=z['ranks']
    ranks=np.where(ranks>=0,ranks,np.nan)
    refs=[c*6+rng.integers(6) for c in rng.permutation([k for k in range(4) if k!=idx//6])]
    ds=[dictionary(rng) for _ in refs];order=rng.permutation(21);menu=rng.permutation(11)
    readers=[net(home/'quantity-print-fit/results',s,'tracked') for s in range(2)]
    models=fitted(home);out=[]
    for face in (0,1):
        scans=[printed(rng,face,d) for d in ds]
        addr=[[addresses(img,d,readers[s],False) for img,d in zip(scans,ds)] for s in range(2)]
        face_score=[]
        for j,(weights,coefs) in enumerate(models):
            s=j//3%2
            face_score.append([run_arm('frozen',ranks[idx,s],ds,ranks[refs,s],addr[s],
                                       (lambda x,w=w:x@w,c),order,menu) for w,c in zip(weights,coefs)])
        out.append(face_score)
    return np.array(out).reshape(2,4,3,24,2,4)


def evaluate(home,bank):
    folder=home/f'quantity-sign-{bank}'
    with np.load(folder/'balance-films.npz') as file:tray=physical(fitted(home),dict(file),bank)
    seeds=np.random.SeedSequence([bank,201]).spawn(24)
    with ProcessPoolExecutor(8) as pool:
        views=np.array(list(pool.map(board,[(home,bank,i,seeds[i]) for i in range(24)])))
    held=views.reshape(4,6,*views.shape[1:])[[1,3]].mean(1)
    worst=held[...,0].min((0,1,5));means=held[...,0].mean((0,1,5))
    passed=(worst>=.95)&(tray[...,:2].min(-1)>=.95);fraction=passed.mean(-1)
    delta=fraction[:,0]-fraction[:,1]
    d=dict(qualified=bool(((delta>=.20)&(fraction[:,0]>=.75)).sum()>=3),
           arms=ARMS,tray_axes='seed,arm,panel,equivalence/join/whole layout',
           tray=tray.tolist(),path_worst=worst.tolist(),path_mean=means.tolist(),
           panel_pass=passed.tolist(),fraction=fraction.tolist(),gain=delta.tolist(),panels=24,layouts=24)
    (folder/'four-joins.json').write_text(json.dumps(d,indent=2))
    np.savez_compressed(folder/'four-joins.npz',views=views,tray=tray)
    print(bank,d['qualified'],passed.sum(-1).tolist(),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path);p.add_argument('bank',type=int);a=p.parse_args()
    evaluate(a.home.resolve(),a.bank)
