"""Encode an actual, externally witnessed single departure and its reverse with archived heads."""
import argparse,json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from dense_motion.quantity_pairing_replay import readers
from dense_motion.repaint_folded_predict import regions
from dense_motion.shared_ownership_predict import predict
from pixel_detail.transfer_sets import scene_partitions
from set_comparison.train import region_features
from metric_geometry.score import vectors


@torch.inference_mode()
def encode(args):
    root,p,n=args;home=root.parent;torch.set_num_threads(1)
    dest=root/'events'/p.name
    if dest.exists():return
    with np.load(p) as z:
        a,b=z['endpoints'][:2];clip=z['frames'][np.rint(np.linspace(a,b,5)).astype(int)]
        info={k:z[k] for k in ('box','ring','hopper','empty')}
    keep=info['box'].repeat(8,0).repeat(8,1)&~info['hopper']
    state=np.empty((2,2,2,3,32),float);counts=np.empty((2,2,2),int)
    for s in (0,1):
        nets,head,hs=readers(home,s)
        grid,_=scene_partitions(clip[[0,4]],info,nets,head)
        for rev in (0,1):
            movie=clip[::-1].copy() if rev else clip
            ans=predict(home/'shared-ownership',movie,info['empty'],keep,s)
            masks,_=regions(home,movie,info['empty'],keep,s)
            grouped=[]
            for t,r in enumerate(ans):
                pieces=masks[t*4];labels=np.asarray(r['region_groups'])
                xy=np.array([np.argwhere(m).mean(0) for m in pieces]).reshape(-1,2)
                np.testing.assert_allclose(xy,np.asarray(r['row_column_centers']).reshape(-1,2))
                grouped.append(np.array([pieces[labels==v].any(0) for v in np.unique(labels)]).reshape(-1,128,128))
            rows=region_features(grid.flip([0]) if rev else grid,grouped)
            size=torch.tensor([len(v) for v in rows]);x=pad_sequence(rows,batch_first=True)
            mask=torch.arange(x.shape[1])<size[:,None];counts[rev,:,s]=size.numpy()
            for j,h in enumerate(hs):state[rev,:,s,j]=vectors(h,(x,mask)).numpy()
    tmp=dest.with_suffix('.tmp.npz');np.savez_compressed(tmp,states=state,counts=counts,n=n);tmp.replace(dest)


def run(root):
    root=root.resolve();(root/'events').mkdir(parents=True,exist_ok=True)
    items=[]
    for mf in sorted((root.parent/'paired-emptying/validation').glob('cell-*/manifest.json')):
        for row in json.loads(mf.read_text())['rows']:
            if row['initial'] in (3,5):items.append((root,mf.parent/f"{row['seed']}.npz",row['initial']))
    assert len(items)==128
    with ProcessPoolExecutor(4) as pool:list(pool.map(encode,items))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);run(p.parse_args().root)
