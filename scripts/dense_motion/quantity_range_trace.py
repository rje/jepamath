"""Trace the held-range update against measured targets and known-range demonstrations."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from dense_motion.quantity_compose_shapes import prepare_lessons
from dense_motion.quantity_operator_fit import AffineUpdate
from dense_motion.quantity_range_score import load_panel
from dense_motion.quantity_card_binding import credit


@torch.inference_mode()
def run(root):
    torch.set_num_threads(1)
    ids,features,_,_=load_panel(root)
    cells=(ids%1000000)//10000
    stocks=[]
    for i in range(0,len(ids),2):
        for rank in (0,1):
            stocks.append(features[i:i+2,rank::2,0].mean(0))
    stocks=np.array(stocks)
    prev,check=prepare_lessons(root.parent/'quantity-operation-sign-lessons',718)
    assert check['qualified']
    old,labels,_,oldcells=prev
    old=np.take_along_axis(old,labels[:,:,None,None],axis=1)
    methods=('registered','three_start_example','supplied_difference','true_local_card')
    outcome=np.zeros((2,2,2,len(methods),4))
    for seed in (0,1):
        net=AffineUpdate().eval()
        net.load_state_dict(torch.load(root.parent/'quantity-affine-operator/results'/f'{seed}-proper.pt',map_location='cpu',weights_only=True))
        for lesson,local in enumerate(stocks):
            candidates=stocks[cells!=cells[lesson],:,seed]
            demo=torch.tensor(old[oldcells!=cells[lesson],: ,seed],dtype=torch.float32)
            x=torch.tensor(local[:,seed],dtype=torch.float32)
            for j in (0,1):
                q=x[1+j];a=x[2-j]
                for act,direction in enumerate((-1,1)):
                    b=x[2-j+direction]
                    predictions=[net(a,b,q)[None],net(demo[:,1],demo[:,1+direction],q.expand_as(demo[:,1])),
                                 (q+b-a)[None],x[1+j+direction][None]]
                    for m,y in enumerate(predictions):
                        distances=((y.numpy()[:,None,None]-candidates)**2).sum(-1)
                        outcome[seed,j,act,m]+=credit(distances,2).mean((0,1))/len(stocks)
    actual=json.loads((root/'operator/scores.json').read_text())
    for j,act in np.ndindex(2,2):
        np.testing.assert_allclose(outcome[:,j,act,0,j+2*act],np.asarray(actual['accuracy'])[:,j,act,0],atol=1e-8)
    (root/'transfer-trace.json').write_text(json.dumps(dict(methods=methods,axes='seed, start five or six, departure or arrival, method, selected card four through seven',choices=outcome.tolist()),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path)
    run(p.parse_args().root.resolve())
