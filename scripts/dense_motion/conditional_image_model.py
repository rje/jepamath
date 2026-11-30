"""Frozen evidence and small trainable heads for physical separation decisions."""
from pathlib import Path

import numpy as np
import torch
from torch import nn

from dense_motion.appearance_lesson_fit import inputs, model
from dense_motion.binding_curves_fit import BindingModel
from dense_motion.crowded_binding_fit import read

ARMS=('scores','image','chain_only')


def readers(home,seed):
    w=torch.load(home/'turn-nudge/results'/f'{seed}-both.pt',map_location='cpu',weights_only=True)
    mot=BindingModel('raw').eval();mot.load_state_dict(w['motion'])
    app=model().eval();app.load_state_dict(w['appearance'])
    return mot,app


@torch.inference_mode()
def features(bank,mot,app):
    from dense_motion.direction_curriculum_score import batch_scores
    motion=batch_scores(mot,bank['x'])
    chunks=[]
    embedding=app[:-1]
    for patch in torch.from_numpy(bank['patch']).split(256):
        x=inputs(patch,'full')
        representations=[embedding(x.flip(dims) if dims else x) for dims in ((),(-1,),(-2,),(-1,-2))]
        image=torch.stack([app[-1](v).sigmoid() for v in representations]).mean(0)
        hidden=torch.stack(representations).mean(0).asinh()
        chunks.append(torch.cat((image,hidden),dim=1))
    images=torch.cat(chunks)
    probs=torch.column_stack((torch.tensor(motion),images[:,0]))
    scores=torch.logit(probs.clamp(1.e-6,1.-1.e-6)).clamp(-12.,12.)/4.
    return torch.cat((scores,images[:,1:]),dim=1).numpy()


def head():
    return nn.Sequential(nn.Linear(50,32),nn.SiLU(),nn.Linear(32,1))


def head_inputs(x,arm):
    if arm!='scores':return x
    x=x.clone()
    x[:,2:]=0
    return x


@torch.inference_mode()
def votes(root,x,s):
    outputs={'fixed':(x[:,:2]<0).all(1),'motion':x[:,0]<0}
    X=torch.from_numpy(x)
    for name in ARMS:
        net=head().eval();net.load_state_dict(torch.load(root/'results'/f'{s}-{name}.pt',weights_only=True,map_location='cpu'))
        outputs[name]=net(head_inputs(X,name)).flatten().numpy()<0
    return outputs
