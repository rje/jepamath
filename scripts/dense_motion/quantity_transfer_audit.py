"""Score the fixed phone-photo panel and isolate moving-panel responses."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch

from dense_motion.quantity_clutter_unit import OBS, make_scene, movie, schedule
from dense_motion.quantity_path_camera import centers
from dense_motion.quantity_thin_unit_exam import models


@torch.inference_mode()
def points(net, rgb, reference):
    residual = abs(rgb.astype('f') - reference).max(-1).clip(0, 48) / 48
    heat = net(torch.from_numpy(residual[None, None])).square()[0, 0].numpy()
    return centers(heat)


def photos(home, source, nets):
    labels = json.loads(Path(__file__).with_name('quantity-phone-labels.json').read_text())
    rows = []
    for photo in labels['photos']:
        if photo['count'] is None:
            continue
        with Image.open(source / 'sample' / photo['file']) as file:
            original = ImageOps.exif_transpose(file).convert('RGB')
        for scale in (128, 64):
            view = np.asarray(ImageOps.contain(original, (scale, scale), Image.Resampling.LANCZOS))
            height, width = view.shape[:2]
            y, x = np.indices((height, width))
            rim = (y < height*.05) | (y >= height*.95) | (x < width*.05) | (x >= width*.95)
            bg = np.median(view[rim], axis=0).astype('u1')
            frame = np.full((128, 128, 3), bg, dtype='u1')
            top, left = (128-height)//2, (128-width)//2
            frame[top:top+height, left:left+width] = view
            counts = [len(points(net, frame, bg)) for net in nets]
            rows.append(dict(id=photo['i'], truth=photo['count'], scale=scale, counts=counts))
    splits = []
    for scale in (128, 64):
        for half in (0, 1):
            selected = [r for r in rows if r['id']//20 == half and r['scale'] == scale]
            error = np.array([r['counts'] + [1] for r in selected]) - np.array([r['truth'] for r in selected])[:, None]
            splits.append(dict(scale=scale,half=half,n=len(selected),exact=(error==0).mean(0).tolist(),
                               mae=abs(error).mean(0).tolist(),bias=error.mean(0).tolist()))
    return dict(order=['frozen0','ordinary0','mixed0','frozen1','ordinary1','mixed1','constant_one'],
                splits=splits, samples=rows)


def trace(home, nets):
    records = []
    saved = np.load(home/'quantity-sign-1002/thin-scores.npz')['reads']
    for i in range(24):
        rng = np.random.default_rng([1002, i, 994])
        plan = schedule(rng, ensure_clearance=True)
        frames, scenery, truth = movie(make_scene(rng,i//6), plan, True, True, 0)
        for j,t in enumerate(OBS):
            changed = np.any(scenery[t] != scenery[0], axis=(0,2))
            strip = np.convolve(changed.astype(int),np.ones(5),mode='same') > 0
            for a in (3, 4, 5):
                full = points(nets[a],frames[t],scenery[0])
                on_strip = int(strip[np.rint(full[:,1]).astype(int)].sum())
                empty = points(nets[a],scenery[t],scenery[0])
                assert len(full) == saved[i,1,1,1,1,a-3,0,j]
                records.append(dict(layout=i,t=t,arm=a-3,truth=int(truth[j]),read=len(full),strip=on_strip,
                                    empty=len(empty),clean_read=len(points(nets[a],frames[t],scenery[t]))))
                if i==0 and a==5:
                    np.savez_compressed(home/'quantity-thin-removal'/f'trace-{t}.npz',rgb=frames[t],
                                        points=full,truth=truth[j],strip=strip)
    return records


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('home',type=Path)
    p.add_argument('photos',type=Path)
    a = p.parse_args()
    nets = models(a.home)
    dest = a.home/'quantity-thin-removal'
    for name, data in [('phone',photos(a.home,a.photos,nets)),('trace',trace(a.home,nets))]:
        (dest/(name+'.json')).write_text(json.dumps(data,indent=2)+'\n')
