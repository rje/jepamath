"""Construct and encode the two-object foil for a four-object starting stock."""
import argparse,json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from dense_motion.quantity_operator_stocks import render_states
from dense_motion.quantity_pairing_replay import readers
from dense_motion.repaint_folded_predict import regions
from dense_motion.shared_ownership_predict import predict
from metric_geometry.score import vectors
from pixel_detail.transfer_sets import scene_partitions
from resize_lesson.render import build,scene
from set_comparison.train import region_features


@torch.inference_mode()
def stage(args):
    stocks,path=args;home=stocks.parent
    torch.set_num_threads(1);out=stocks/'foils'/path.name
    if out.exists():return
    ident=int(path.stem);bank=ident//1000000;c=ident%1000000//10000
    data,meta,movies=build(ident,c,True,stock_counts=(2,2,3,3,4,4,5,5))
    info={k:data[k] for k in ('empty','box','ring','hopper')}
    keep=data['box'].repeat(8,0).repeat(8,1)&~data['hopper'];base=scene(ident,c)
    found=[];reasons=[]
    with np.load(path) as z:
        for k in (6,7):
            frames,reason=render_states(base,meta['meta'][k],[bank,ident,k],(3,2,1,0),keep,data['empty'],movies[k][1][::4])
            np.testing.assert_array_equal(frames[1:],z['frames'][k-2]);found.append(frames[0]);reasons.append(reason or str(z['reason'][k-2]))
    emb=np.zeros((2,2,32));valid=np.array(reasons)==''
    for s in (0,1):
        nets,final,heads=readers(home,s)
        grid,_=scene_partitions(np.stack([f[0] for f in found]),info,nets,final)
        for k in np.flatnonzero(valid):
            clip=found[k];ans=predict(home/'shared-ownership',clip,info['empty'],keep,s)[0]
            mask,_=regions(home,clip,info['empty'],keep,s);ids=np.asarray(ans['region_groups'])
            groups=np.array([mask[0][ids==g].any(0) for g in np.unique(ids)]).reshape(-1,128,128)
            row=region_features(grid[k:k+1],[groups]);x=pad_sequence(row,batch_first=True)
            emb[k,s]=vectors(heads[2],(x,torch.ones(x.shape[:2],dtype=torch.bool))).numpy()[0]
    tmp=out.with_suffix('.tmp.npz');np.savez_compressed(tmp,emb=emb,valid=valid,reason=reasons,clips=found);tmp.replace(out)


def run(stocks):
    (stocks/'foils').mkdir(exist_ok=True);paths=sorted((stocks/'films').glob('*.npz'))
    with ProcessPoolExecutor(6) as pool:list(pool.map(stage,[(stocks,p) for p in paths]))
    admitted=0;rejected={}
    for p in paths:
        with np.load(stocks/'foils'/p.name) as z:
            admitted+=int(z['valid'].sum())
            if not z['valid'].all():rejected[p.stem]=z['reason'].tolist()
    record=dict(admitted=admitted,total=2*len(paths),rejected=rejected,adequate=bool(admitted>=1.5*len(paths)))
    (stocks/'foil-admission.json').write_text(json.dumps(record,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stocks',type=Path);run(p.parse_args().stocks.resolve())
