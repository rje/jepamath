"""Compare research curricula on independent physical tray and path draws."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from dense_motion.quantity_balance_exam import score_code
from dense_motion.quantity_path_exam import run_arm
from dense_motion.quantity_print_exam import net
from dense_motion.quantity_signed_print_exam import addresses,dictionary,printed
from dense_motion.quantity_teaching_order import ARMS


@torch.inference_mode()
def evaluate(home,bank):
    folder=home/f'quantity-sign-{bank}'
    with np.load(folder/'balance-films.npz') as f:tray=dict(f)
    with np.load(folder/'path-camera.npz') as f:camera=f['ranks']
    camera=np.where(camera>=0,camera,np.nan)
    rng=np.random.default_rng([bank,950])
    refs=np.array([rng.choice([j for j in range(24) if j//6!=i//6]) for i in range(24)])
    readers=[net(home/'quantity-print-fit/results',s,'tracked') for s in range(2)]
    models=[];trays=[]
    for seed in range(4):
        fitted=[];tray_scores=[]
        for arm in ARMS:
            state=torch.load(home/'quantity-teaching-order/results'/f'{seed}-{arm}.pt',weights_only=True,map_location='cpu')
            w=state['net']['weight'].numpy()[0]/5
            transform=lambda x,w=w:x@w
            coef=state['coef'].numpy();fitted.append((transform,coef))
            eq,add=score_code(transform,coef,tray,seed%2,refs)
            tray_scores.append([eq.mean(),add.mean(),(eq.all(1)&add.all(1)).mean()])
        models.append(fitted);trays.append(tray_scores)
    rng=np.random.default_rng([bank,201]);scores=[]
    for i in range(24):
        refs=[c*6+rng.integers(6) for c in rng.permutation([j for j in range(4) if j!=i//6])]
        ds=[dictionary(rng) for _ in refs];order=rng.permutation(21);menu=rng.permutation(11)
        board=[]
        for face in (0,1):
            scans=[printed(rng,face,d) for d in ds]
            addr=[[addresses(img,d,readers[s],False) for img,d in zip(scans,ds)] for s in range(2)]
            board.append([[run_arm(arm,camera[i,seed%2],ds,camera[refs,seed%2],addr[seed%2],models[seed][j],order,menu)
                           for j,arm in enumerate(ARMS)] for seed in range(4)])
        scores.append(board)
    scores=np.array(scores);trays=np.array(trays)
    held=scores.reshape(4,6,*scores.shape[1:])[[1,3]].mean(1)
    worst=held[...,0].min((0,1,4))
    pooled=held[...,0].mean((0,1,4))
    qualified=(worst>=.95)&(trays[:,:,:2].min(2)>=.95)
    d=dict(arms=ARMS,reader=[0,1,0,1],layouts=24,qualified=qualified.tolist(),
           path_min_per_seed_arm=worst.tolist(),path_average_per_seed_arm=pooled.tolist(),
           staged_minus_interleaved=(pooled[:,0]-pooled[:,1]).tolist(),
           path_axes='held palette,font,seed,arm,film/written,slice',path=held.tolist(),
           tray_axes='seed,arm,equivalence/join/complete layout',tray=trays.tolist())
    (folder/'order.json').write_text(json.dumps(d,indent=2))
    np.savez_compressed(folder/'order-scores.npz',scores=scores)
    print(bank,'pass',qualified.tolist(),'staged advantage',d['staged_minus_interleaved'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path);p.add_argument('banks',type=int,nargs='+');a=p.parse_args()
    for bank in a.banks:evaluate(a.home.resolve(),bank)
