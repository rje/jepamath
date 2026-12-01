"""Replace worked-card examples with physical films on the same larger-range card queries."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch

from dense_motion.quantity_card_binding import credit
from dense_motion.quantity_operator_fit import AffineUpdate, read_events
from dense_motion.quantity_range_score import load_panel


@torch.inference_mode()
def run(home,worked=False):
    torch.set_num_threads(1)
    student=home/'quantity-successor-student'
    if not worked and all(json.loads((student/path).read_text())['qualified'] for path in ('development/decision.json','retention/scores.json')):
        return
    ids,feat,_,_=load_panel(home/'quantity-range-wider')
    bank=np.array([feat[i:i+2,rank::2,0].mean(0) for i in range(0,len(ids),2) for rank in (0,1)])
    cells=ids%1000000//10000
    e,_=read_events(home/'quantity-action-four')
    assert len(e)==86
    names=['original','wider_curriculum','student','shuffled_student']
    if worked:
        names.extend(['mixed_format','shuffled_mixed_format'])
    rates=np.zeros((2,2,len(names),3))
    for seed in (0,1):
        films=torch.from_numpy(e[:,:,:,seed])
        folders=['quantity-affine-operator','quantity-wider-curriculum','quantity-successor-student','quantity-successor-student']
        if worked:folders+=['quantity-worked-format']*2
        for method,folder in enumerate(folders):
            model=AffineUpdate().eval();arm='shuffled' if method in (3,5) else 'proper'
            model.load_state_dict(torch.load(home/folder/'results'/f'{seed}-{arm}.pt',map_location='cpu',weights_only=True))
            for i,stock in enumerate(bank[:,:,seed]):
                answers=bank[cells!=cells[i],:,seed]
                for j in (1,2):
                    q=torch.tensor(stock[j],dtype=films.dtype).expand(len(e),-1)
                    hits=[]
                    for direction in (-1,1):
                        a,b=films[:,1+direction].unbind(1)
                        pred=model(a,b,q).numpy()
                        dist=((pred[:,None,None]-answers)**2).sum(-1)
                        hits.append(credit(dist,2)[:,:,j+direction])
                    rates[seed,j-1,method]+=np.stack([*hits,hits[0]*hits[1]],axis=-1).mean((0,1))/len(bank)
    destination=home/'quantity-worked-format' if worked else student
    (destination/'film-trace.json').write_text(json.dumps(dict(methods=names,axes='seed, starting five or six, method, departure/arrival/both',scores=rates.tolist(),events=len(e)),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path)
    run(p.parse_args().home.resolve())
