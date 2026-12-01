"""Use complete real frames to cross photographic scale, grid structure and multiplicity."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
import torch


def small(frame):
    return np.array(Image.fromarray(frame).resize((64,48),Image.Resampling.LANCZOS))


def canvases(piece,empty,site):
    def expand(frame):return frame.repeat(2,0).repeat(2,1)
    single=expand(piece)
    four=np.tile(piece,(2,2,1))
    blank=np.tile(empty,(2,2,1))
    one=blank.copy();y,x=divmod(site,2);one[y*48:(y+1)*48,x*64:(x+1)*64]=piece
    # Every (RGB, empty RGB) pair appears exactly four times in each alternative,
    # at permuted pixel locations. This implies equality of all joint and difference histograms.
    for orig,enlarged,tiled in [(piece,single,four),(empty,expand(empty),blank)]:
        assert all(np.array_equal(enlarged[dy::2,dx::2],orig) for dy in range(2) for dx in range(2))
        assert all(np.array_equal(tiled[dy*48:(dy+1)*48,dx*64:(dx+1)*64],orig) for dy in range(2) for dx in range(2))
    return np.stack([single,four,one]),np.stack([expand(empty),blank,blank])


@torch.inference_mode()
def audit(data,out,nets=None,split='train'):
    from dense_motion.quantity_real_insert_source import read
    from dense_motion.quantity_scene_stock_exam import networks
    torch.set_num_threads(1)
    if nets is None:nets=networks(out/'results')
    manifest=json.loads((out/'verified-table-files.json').read_text())
    rows=[]
    for row in manifest:
        if row['split']!=split:continue
        empty=small(read(data/row['frames'][0]))
        for n in (0,1,2):
            piece=small(read(data/row['frames'][n]))
            for site in range(4):
                frames,refs=canvases(piece,empty,site)
                x,b=[torch.from_numpy(f).permute(0,3,1,2).float()/255 for f in (frames,refs)]
                pred=[(net(x,b)-net(b,b)).tolist() for net in nets]
                if not rows and n!=0:raise AssertionError('first example should be empty')
                if len(rows)==4:np.savez_compressed(out/'complete-panel-example.npz',rgb=frames,reads=pred)
                rows.append(dict(group=row['group'],stock=n,site=site,pred=pred))
    vals=np.array([r['pred'] for r in rows]);stock=np.array([r['stock'] for r in rows]);used=stock>0
    pred=np.rint(vals)
    zero_ok=bool((abs(vals[~used])<1e-5).all())
    n_views=sum(r['split']==split for r in manifest)
    assert len(rows)==12*n_views and zero_ok
    summary=dict(n_layout_camera=n_views,unique_stock_views=3*n_views,empty_zero=zero_ok,
                 large_exact=(pred[used,:,0]==stock[used,None]).mean(0).tolist(),
                 four_exact=(pred[used,:,1]==4*stock[used,None]).mean(0).tolist(),
                 one_small_exact=(pred[used,:,2]==stock[used,None]).mean(0).tolist(),
                 conserved=(pred[used,:,0]==pred[used,:,2]).mean(0).tolist(),
                 ordered=(vals[used,:,1]>vals[used,:,0]).mean(0).tolist())
    return dict(summary=summary,rows=rows)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
    r=audit(a.source,a.out);(a.out/'complete-panels.json').write_text(json.dumps(r,indent=2));print(r['summary'])
