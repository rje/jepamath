"""Score frozen readers on chronological real tabletop insertions from OCID."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from dense_motion.quantity_density_exam import load_model
from dense_motion.quantity_product_source import peaks


@torch.inference_mode()
def measure(root, home):
    models = [load_model(home/'quantity-high-stock','context',seed) for seed in (0,1)]
    sequences = []
    skipped = []
    for rgb in sorted(root.glob('*/seq*/rgb')):
        paths = sorted(rgb.glob('*.png'))
        if len(paths) < 11:
            skipped.append(str(rgb.relative_to(root)))
            continue
        paths = paths[:11]
        frames, label_ids = [], []
        for path in paths:
            with Image.open(path) as im:
                frames.append(np.array(im.convert('RGB').resize((128,96),Image.Resampling.LANCZOS)))
            with Image.open(rgb.parent/'label'/path.name) as im:
                label_ids.append(np.unique(np.asarray(im)).tolist())
        residual = abs(np.asarray(frames).astype('i2') - frames[0]).max(-1).clip(0,48).astype('f')/48
        padded = np.pad(residual,((0,0),(16,16),(0,0)))
        signal = torch.from_numpy(padded[:,None])
        counts = [[peaks(h) for h in model(signal).square()[:,0].numpy()] for model in models]
        sequences.append(dict(view=rgb.parent.parent.name,scene=rgb.parent.name,
                              paths=[str(p.relative_to(root)) for p in paths],read=counts,
                              residual_mass=residual.sum((1,2)).tolist(),label_ids=label_ids))
    if not sequences:
        raise ValueError('No complete sequences in selected root')
    views = {}
    for view in ('top','bottom'):
        rows = [s for s in sequences if s['view']==view]
        if not rows:
            continue
        values = np.array([s['read'] for s in rows])
        error = values - np.arange(11)
        changes = np.diff(values,axis=-1)
        views[view] = dict(n=len(rows),exact=(error[:,:,1:]==0).mean((0,2)).tolist(),
                           exact_by_stock=(error==0).mean(0).tolist(),mae=abs(error[:,:,1:]).mean((0,2)).tolist(),
                           increment=(changes==1).mean((0,2)).tolist(),empty_false=(values[:,:,0]!=0).mean(0).tolist(),
                           mass_increases=float((np.diff([s['residual_mass'] for s in rows])>0).mean()))
    return dict(views=views,sequences=sequences,skipped=skipped)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('home',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    result=measure(a.root,a.home)
    a.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result['views'],indent=2))
