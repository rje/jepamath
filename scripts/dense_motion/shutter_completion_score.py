"""Reapply the same chronological reader using a learned ranking of available views."""
import argparse
import json
from pathlib import Path
import torch
import numpy as np

from dense_motion.shutter_score import run
from dense_motion.shutter_completion_fit import model, inputs


@torch.inference_mode()
def evaluate(root, relative=False):
    fit = root.parent/'shutter-completion' if relative else root
    tolerance = json.loads((root/'tolerance.json').read_text()) if relative else None
    pieces = [np.load(root/'held'/f'{c}.npz') for c in range(4)]
    ids = np.concatenate([p['ids'] for p in pieces])
    assert len(set(ids)) == len(ids) == 64 and (ids//1000000 == (407 if relative else 405)).all()
    crops = np.concatenate([p['crops'] for p in pieces])
    target = np.concatenate([p['quality'] for p in pieces])
    quality, diagnostics = {}, {}
    for seed in (0,1):
        for arm in ('future','shuffle'):
            net = model().eval()
            net.load_state_dict(torch.load(fit/'results'/f'{seed}-{arm}.pt',map_location='cpu',weights_only=True))
            pred = np.concatenate([net(inputs(c,'cpu')).flatten().numpy() for c in crops]).reshape(64,32)
            quality[seed,arm] = np.pad(pred,((0,0),(1,0)))
            groups=pred.reshape(64,8,4)
            diagnostics[f'{seed}_{arm}'] = dict(rmse=float(np.sqrt(np.mean((pred-target)**2))),
                mean_by_opening=groups.mean((0,1)).tolist(),
                accepted_by_opening=(groups>=.8).mean((0,1)).tolist(),
                full_selected=float((groups.argmax(-1)==3).mean()))
    np.savez_compressed(root/'quality.npz',ids=ids,target=target,
                        **{f'{s}_{a}':v for (s,a),v in quality.items()})
    (root/'quality.json').write_text(json.dumps(diagnostics,indent=2)+'\n')
    run(root,quality,tolerance)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--relative',action='store_true')
    a=p.parse_args()
    evaluate(a.root,a.relative)
