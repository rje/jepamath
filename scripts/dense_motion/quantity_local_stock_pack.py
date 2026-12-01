"""Build an RGB-only training package for matched small and expanded physical exposure."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from dense_motion.quantity_real_insert_source import read
from dense_motion.quantity_real_box_source import box
from dense_motion.quantity_scene_stock_data import groups


def pack(data,out):
    manifest=json.loads((out/'source.json').read_text())
    if not json.loads((out/'quality.json').read_text())['qualified']:
        raise ValueError('Registered box-source threshold missed')
    layouts=[];all_frames=[];all_boxes=[]
    for group,views in groups(manifest,'train').items():
        sequences=[];detections=[]
        for view in ('top','bottom'):
            frames=np.stack([read(data/p) for p in views[view]])
            # Recompute every training region from RGB. Ground truth cannot select examples.
            rectangles=[box(a,b) for a,b in zip(frames,frames[1:])]
            sequences.append(frames);detections.append([r if r is not None else [0,0,0,0] for r in rectangles])
        layouts.append(group);all_frames.append(sequences);all_boxes.append(detections)
    order=np.argsort(layouts);layouts=[layouts[i] for i in order]
    scenes=np.array(all_frames,dtype='u1')[order];boxes=np.array(all_boxes,dtype='i2')[order]
    assert scenes.shape==(19,2,11,96,128,3) and boxes.shape==(19,2,10,4)
    assert all(k.startswith('ARID20') for k in layouts[:7]) and all(k.startswith('YCB10') for k in layouts[7:])
    uploads=out/'upload';uploads.mkdir(exist_ok=True)
    path=uploads/'real-localized.npz';np.savez_compressed(path,scenes=scenes,boxes=boxes)
    res=dict(qualified=True,layouts=layouts,teaching_steps=380,empty_boxes=int((boxes==0).all(-1).sum()),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    (out/'preflight.json').write_text(json.dumps(res,indent=2));print(res['sha256'],res['empty_boxes'])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
    pack(a.source,a.out)
