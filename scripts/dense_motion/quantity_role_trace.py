"""Factorially replace individual numeric input roles at a failed visual-code exam."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch

from dense_motion.quantity_card_binding import credit
from dense_motion.quantity_operator_fit import AffineUpdate


@torch.inference_mode()
def run(root):
    if json.loads((root/'development/decision.json').read_text())['qualified']:return
    torch.set_num_threads(1)
    panel=root/'development/perception'
    ids=json.loads((panel/'admission.json').read_text())['selected']
    values=[]
    for ident in ids:
        with np.load(panel/'features'/f'{ident}.npz') as z:values.append(z['emb'][:,0,:,0])
    paired=(np.array(values)[::2]+np.array(values)[1::2])*.5
    mem=np.stack([v[rank::2] for v in paired for rank in (0,1)])
    exact=np.broadcast_to(np.arange(4,8)[None,:,None],mem.shape)
    cells=np.array(ids)%1000000//10000
    observations=[]
    for head in (root,root.parent/'quantity-exact-code'):
        rates=np.zeros((2,2,2,2,2,3));means=np.zeros((2,2,2,2,2,2))
        for s in (0,1):
            net=AffineUpdate().eval();net.load_state_dict(torch.load(head/'results'/f'{s}-proper.pt',weights_only=True,map_location='cpu'))
            for dr,qr,ar in np.ndindex(2,2,2):
                demo,queries,output=[torch.tensor((mem,exact)[role][:,:,s].copy(),dtype=torch.float32) for role in (dr,qr,ar)]
                for j in (1,2):
                    k=3-j;hits=[]
                    for a,d in enumerate((-1,1)):
                        inputs=[v[:,idx,None].expand(-1,32) for v,idx in ((demo,k),(demo,k+d),(queries,j))]
                        y=net(*inputs).double().mean(1).numpy()
                        distance=abs(y[:,None,None]-output.numpy()[None])
                        hit=credit(distance,2)[:,:,j+d]
                        hits.append(hit[cells[:,None]!=cells])
                        means[s,j-1,dr,qr,ar,a]=np.mean(y)
                    rates[s,j-1,dr,qr,ar]=np.stack([*hits,hits[0]*hits[1]]).mean(1)
        refdir='visual' if head==root else 'exact_reference'
        original=json.loads((root/'development'/refdir/'scores.json').read_text())
        np.testing.assert_allclose(rates[:,:,0,0,0,:2],np.array(original['accuracy'])[...,0],atol=1e-8)
        observations.append(dict(scores=rates.tolist(),mean_predictions=means.tolist()))
    (root/'role-trace.json').write_text(json.dumps(dict(heads=['inferred_training','exact_training'],axes='seed, start five/six, demo exact flag, query exact flag, answer exact flag, departure/arrival/both',results=observations),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);run(p.parse_args().root.resolve())
