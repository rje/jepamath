"""Apply two frozen action maps to sign-grounded visual prototypes with no intermediate readout."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from dense_motion.quantity_operator_fit import AffineUpdate, read_events
from dense_motion.quantity_operator_score import memories


PATHS = [(3,1,1),(3,1,-1),(3,-1,1),(4,-1,-1),(4,-1,1),(4,1,-1)]
METHODS = ('proper','shuffled','first_only','second_only','initial','supplied','true_intermediate')


@torch.inference_mode()
def score(home, output, event_bank=None, lessons=None):
    torch.set_num_threads(1)
    mem, labels, _, cells = memories(home) if lessons is None else lessons
    events, ids = read_events(event_bank or home/'quantity-affine-confirm-events')
    assert len(np.unique(ids)) == len(events) > 1
    result = np.zeros((2,len(PATHS),len(METHODS)), dtype=float)
    single = np.zeros((2,len(PATHS)))
    for seed in (0,1):
        models = []
        for arm in METHODS[:2]:
            model = AffineUpdate().eval()
            model.load_state_dict(torch.load(home/'quantity-affine-operator/results'/f'{seed}-{arm}.pt', map_location='cpu', weights_only=True))
            models.append(model)
        film = torch.from_numpy(events[:,:,:,seed])
        for p,(start,first,second) in enumerate(PATHS):
            a,b = film[:,first+1].unbind(1)
            c,d = film.roll(-1,0)[:,second+1].unbind(1)
            for lesson in range(len(mem)):
                q = torch.tensor(mem[lesson,labels[lesson,start-2],seed],dtype=a.dtype).expand_as(a)
                intermediate = torch.tensor(mem[lesson,labels[lesson,start+first-2],seed],dtype=a.dtype).expand_as(a)
                learned = models[0](a,b,q)
                preds = [models[0](c,d,learned),models[1](c,d,models[1](a,b,q)),learned,
                         models[0](c,d,q),q,q+(b-a)+(d-c),models[0](c,d,intermediate)]
                cross = cells!=cells[lesson]
                candidates = mem[cross,:,seed]
                values = torch.stack(preds).numpy().astype(float)
                dist = (candidates**2).sum(-1)[None,None] - 2*np.einsum('mev,lkv->melk',values,candidates,optimize=True)
                best = dist==dist.min(-1,keepdims=True)
                answers = labels[cross,start+first+second-2]
                index = np.arange(len(answers))
                credit = best[:,:,index,answers]/best.sum(-1)
                middle = labels[cross,start+first-2]
                single[seed,p] += (best[2][:,index,middle]/best[2].sum(-1)).mean()/len(mem)
                result[seed,p] += credit.mean((1,2))/len(mem)
    checks = (result[:,:,0]>=.75).all() and ((result[:,[0,3],0]-result[:,[0,3],1])>=.20).all()
    data = dict(qualified=bool(checks),paths=PATHS,methods=METHODS,scores=result.tolist(),
                one_step=single.tolist(),films=len(ids),lessons=len(mem),cross_cell_pairs=int((cells[:,None]!=cells).sum()))
    output.write_text(json.dumps(data,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('home',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    score(args.home.resolve(),args.output)
