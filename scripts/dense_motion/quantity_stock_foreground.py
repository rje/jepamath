"""A frozen-reader intervention holding either the real object pixels or the scenery."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from dense_motion.quantity_scene_stock_exam import networks


def resize(image):
    return np.array(Image.fromarray(image).resize((128,96),Image.Resampling.LANCZOS))


def load(path):
    with Image.open(path) as img:return np.array(img)


@torch.inference_mode()
def layout(data,row,nets):
    paths=[data/p for p in row['frames']]
    initial=load(paths[0])
    base=resize(initial)
    support=np.unique(load(paths[0].parent.parent/'label'/paths[0].name))
    readings=[];examples=[]
    for k,path in enumerate(paths):
        frame=load(path)
        mask=load(path.parent.parent/'label'/path.name)
        ids=np.setdiff1d(np.unique(mask),support)
        assert len(ids)==k
        fg=np.isin(mask,ids)[:,:,None]
        views=np.stack([base,resize(frame),resize(np.where(fg,frame,initial)),resize(np.where(fg,initial,frame))])
        if k==5:examples=views
        x=torch.from_numpy(views).permute(0,3,1,2).float()/255
        predictions=[]
        for net in nets:
            pred=net(x,x[:1].expand_as(x));pred=pred-pred[:1]
            predictions.append(pred.tolist())
        readings.append(predictions)
    return np.array(readings),examples


def run(data,out,nets=None,order=None):
    torch.set_num_threads(1)
    manifest=json.loads((out/'verified-table-files.json').read_text())
    if nets is None:nets=networks(out/'results')
    rows=[];views={}
    for r in manifest:
        if r['split']!='validation':continue
        values,example=layout(data,r,nets)
        if not rows:np.savez_compressed(out/'foreground-example.npz',rgb=example,read=values[5])
        rows.append(dict(group=r['group'],values=values.tolist()))
    for view in ('top','bottom'):
        values=np.array([r['values'] for r in rows if r['group'].split('/')[2]==view])[:,1:]
        truth=np.arange(1,11)[None,:,None]
        background=values[:,:,:,3]
        corr=[]
        for j in range(4):
            corrs=[]
            for r in background[:,:,j]:
                if np.std(r)>1e-8:corrs.append(float(np.corrcoef(r,np.arange(1,11))[0,1]))
            corr.append(float(np.mean(corrs)) if corrs else None)
        views[view]=dict(full_exact=(np.rint(values[:,:,:,1])==truth).mean((0,1)).tolist(),
                      full_mae=abs(values[:,:,:,1]-truth).mean((0,1)).tolist(),
                      objects_exact=(np.rint(values[:,:,:,2])==truth).mean((0,1)).tolist(),
                      objects_mae=abs(values[:,:,:,2]-truth).mean((0,1)).tolist(),
                      scenery_abs=abs(background).mean((0,1)).tolist(),
                      scenery_nonzero=(np.rint(background)!=0).mean((0,1)).tolist(),scenery_mean_layout_correlation=corr)
    report=dict(order=order or ['aligned0','shuffled0','aligned1','shuffled1'],conditions=['empty','original','objects','scenery'],views=views,rows=rows)
    (out/'foreground.json').write_text(json.dumps(report,indent=2))
    print(views)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();run(a.source,a.out)
