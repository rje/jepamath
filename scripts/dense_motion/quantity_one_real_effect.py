"""Decompose one recorded unit step with an intervention on the added item's RGB."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from dense_motion.quantity_stock_foreground import load,resize
from dense_motion.quantity_scene_stock_exam import networks


@torch.inference_mode()
def study(data,out,nets=None,order=None,manifest_path=None):
    torch.set_num_threads(1)
    if nets is None:
        current=networks(out/'results',('conserve','control'))
        original=networks(out.parent/'quantity-real-stock/results')
        nets=[original[0],*current[:2],original[2],*current[2:]]
    if order is None:order=['original0','conserve0','control0','original1','conserve1','control1']
    assert len(order)==len(nets)
    rows=[]
    m=json.loads((manifest_path or out/'verified-table-files.json').read_text())
    for row in m:
        if row['split']!='validation':continue
        paths=[data/k for k in row['frames']]
        rgb=[load(p) for p in paths];masks=[load(p.parent.parent/'label'/p.name) for p in paths]
        reference=resize(rgb[0])
        for k in range(1,11):
            new=np.setdiff1d(np.unique(masks[k]),np.unique(masks[k-1]))
            assert len(new)==1
            reg=masks[k]==new[0];before,after=rgb[k-1:k+1]
            obj=np.where(reg[:,:,None],after,before);other=np.where(reg[:,:,None],before,after)
            frames=np.stack([reference,*[resize(f) for f in (before,obj,other,after)]])
            x=torch.tensor(frames).permute(0,3,1,2).float()/255
            read=[]
            for net in nets:
                val=net(x,x[:1].expand_as(x));read.append((val[1:]-val[0]).tolist())
            rows.append(dict(group=row['group'],k=k,area=int(reg.sum()),values=read))
            if len(rows)==5:np.savez_compressed(out/'effect-example.npz',frames=frames[1:],read=read)
    views={}
    for v in ('top','bottom'):
        rr=[r for r in rows if r['group'].split('/')[2]==v]
        before,obj,other,after=np.moveaxis(np.array([r['values'] for r in rr]),-1,0)
        unit=.5*((obj-before)+(after-other))
        background=.5*((other-before)+(after-obj))
        np.testing.assert_allclose(unit+background,after-before,atol=1e-10)
        views[v]=dict(n=len(rr),unit_mean=unit.mean(0).tolist(),other_mean=background.mean(0).tolist(),
                      unit_error=abs(unit-1).mean(0).tolist(),other_error=abs(background).mean(0).tolist(),
                      unit_exact=(abs(unit-1)<.5).mean(0).tolist(),other_exact=(abs(background)<.5).mean(0).tolist(),
                      area_rho=[float(spearmanr([r['area'] for r in rr],y).statistic) for y in unit.T])
    return dict(order=order,views=views,rows=rows)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('data',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
    r=study(a.data,a.out);(a.out/'one-effect.json').write_text(json.dumps(r,indent=2));print(r['views'])
