"""Stage area-matched move/copy pairs with identical final RGB and known sprite support."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import label
from dense_motion.quantity_real_insert_source import read
from dense_motion.quantity_scene_stock_data import groups


def shape(rng):
    radius=int(rng.integers(4,8))
    y,x=np.mgrid[-radius:radius+1,-radius:radius+1]
    field=(abs(x)+abs(y)<=radius) if rng.random()<.5 else x*x+y*y<=radius**2
    return field


def mask_at(sprite, center):
    h,w=sprite.shape;y,x=center
    mask=np.zeros((96,128),bool)
    mask[y-h//2:y-h//2+h,x-w//2:x-w//2+w]=sprite
    return mask


def build(bank,base,out):
    rng=np.random.default_rng(18409)
    images=[];meta=[];destinations=[]
    for index,(scene,views) in enumerate(sorted(bank.items())):
        for view,paths in sorted(views.items()):
            background=read(base/paths[0])
            for rep in range(12):
                small=shape(rng);large=np.repeat(small,2,axis=int(rng.integers(2)))
                slots=np.array([(y,x) for y in (24,71) for x in (24,64,103)])
                pos=slots[rng.permutation(len(slots))[:3]]+rng.integers(-3,4,(3,2))
                a,b,c=pos
                # Vary the departing silhouette on half the moves. Its area stays fixed.
                moving_c=small
                if rep%2==0:
                    area=int(small.sum());width=int(np.ceil(np.sqrt(area)*1.6))
                    moving_c=(np.arange(int(np.ceil(area/width))*width)<area).reshape(-1,width)
                start_copy=mask_at(large,a)
                start_move=mask_at(small,a)|mask_at(moving_c,c)
                final=mask_at(small,a)|mask_at(small,b)
                masks=[start_move,start_copy,final]
                assert [label(m)[1] for m in masks]==[2,1,2]
                assert len({int(m.sum()) for m in masks})==1
                assert (start_copy^final).sum()==(start_move^final).sum()
                color=rng.integers(25,231,3)
                while np.any(np.all(background==color,axis=-1)):
                    color=rng.integers(25,231,3)
                def render(m):
                    image=background.copy()
                    image[m]=color
                    return image
                frames=np.stack([render(m) for m in masks])
                assert np.all(frames[0][mask_at(small,b)]==frames[1][mask_at(small,b)])
                changed=[int(np.any(frame!=frames[2],axis=-1).sum()) for frame in frames[:2]]
                assert changed[0]==changed[1]
                destinations.append(b)
                images.append(frames)
                meta.append(dict(scene=scene,view=view,variant=rep,area=int(final.sum()),changed_pixels=changed[0],
                                 split='source_check' if index%4==0 else 'teach'))
    out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/'matched.npz',rgb=np.array(images),destination_yx=np.asarray(destinations))
    (out/'pairs.json').write_text(json.dumps(meta,indent=2))
    return meta


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('source','data','out'):p.add_argument(key,type=Path)
    args=p.parse_args()
    rows=build(groups(json.loads(args.source.read_text()),'train'),args.data,args.out)
    print(len(rows),'matched pairs',sum(r['split']=='teach' for r in rows),'teaching pairs')
