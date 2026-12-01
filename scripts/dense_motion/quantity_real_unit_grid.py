"""Measure spatial representability and query unique object locations in a frozen scalar map."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from dense_motion.quantity_real_insert_source import read
from dense_motion.quantity_scene_stock_exam import networks


def choose(score,k):
    points=[]
    for pos in np.argsort(-score.ravel(),kind='stable'):
        y,x=divmod(int(pos),score.shape[1])
        if all(max(abs(v-y),abs(u-x))>1 for v,u in points):
            points.append((y,x))
            if len(points)==k:break
    return np.array(points)


def grid_labels(mask,stride):
    # Lanczos output pixel i is centered on native pixel 5*i+2 for this 640x480 camera.
    return mask[2::stride*5,2::stride*5]


@torch.inference_mode()
def run(data,out):
    torch.set_num_threads(1)
    home=out.parent;manifest=json.loads((home/'quantity-real-stock/verified-table-files.json').read_text())
    old=networks(home/'quantity-real-stock/results')
    trained=networks(out/'results',('19-local','19-ordinary'))
    nets=[old[0],old[2],*trained]
    names=['original0','original1','19-local0','19-ordinary0','19-local1','19-ordinary1','random']
    rng=np.random.default_rng(18234);rows=[]
    for r in manifest:
        if r['split']!='validation':continue
        paths=[data/p for p in r['frames']]
        base=torch.from_numpy(read(paths[0])).permute(2,0,1)[None].float()/255
        def labels(p):
            with Image.open(p.parent.parent/'label'/p.name) as im:return np.array(im)
        support=np.unique(labels(paths[0]))
        for k,p in enumerate(paths[1:],1):
            mask=labels(p);items=set(np.unique(mask))-set(support)
            assert len(items)==k
            grids={s:grid_labels(mask,s) for s in (8,4,2)}
            represent={s:len(set(np.unique(g))&items) for s,g in grids.items()}
            frame=torch.from_numpy(read(p)).permute(2,0,1)[None].float()/255
            rgb=torch.cat([frame,base]);signals=torch.cat([rgb,rgb-base],dim=1)
            found=[];locs=[];contributions=[]
            for net in nets:
                h=net.map(signals)[:,0].numpy()
                contributions.append(h[0]-h[1])
            contributions.append(rng.random(grids[8].shape))
            for score in contributions:
                assert score.shape==grids[8].shape
                pts=choose(score,k);ids=grids[8][tuple(pts.T)]
                found.append(len(set(ids)&items));locs.append(pts.tolist())
            rows.append(dict(group=r['group'],k=k,represented=represent,found=found,points=locs))
    views={}
    for v in ('top','bottom'):
        rr=[r for r in rows if r['group'].split('/')[2]==v]
        k=np.array([r['k'] for r in rr])
        def metrics(array):
            hits=np.array(array)
            return dict(complete=(hits==k[:,None]).mean(0).tolist(),instances=(hits.sum(0)/k.sum()).tolist(),
                        by_stock=[(hits[k==i]==i).mean(0).tolist() for i in range(1,11)])
        views[v]=dict(geometry=metrics([[r['represented'][s] for s in (8,4,2)] for r in rr]),
                      probe=metrics([r['found'] for r in rr]))
    return dict(strides=[8,4,2],order=names,views=views,rows=rows)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('data',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
    r=run(a.data,a.out);(a.out/'grid.json').write_text(json.dumps(r,indent=2));print({v:(d['geometry']['complete'],d['probe']['complete']) for v,d in r['views'].items()})
