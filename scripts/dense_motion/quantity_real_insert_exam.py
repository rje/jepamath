"""Evaluate stocks and balanced signed changes across two real camera views."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from dense_motion.quantity_density_exam import load_model
from dense_motion.quantity_product_source import peaks
from dense_motion.quantity_real_insert_source import read
from dense_motion.quantity_real_table_regions import regions
from dense_motion.quantity_thin_unit_exam import ordinary


def readers(home):
    return [load_model(home/('quantity-high-stock' if arm=='context' else 'quantity-real-insertions'),arm,s)
            for s in (0,1) for arm in ('context','paired','shuffled')]


@torch.inference_mode()
def observe(args):
    data,home,row=args
    paths=[data/p for p in row['frames']]
    frames=np.array([read(p) for p in paths])
    residual=abs(frames.astype('i2')-frames[0]).max(-1)
    signal=torch.tensor(np.pad(residual.clip(0,48),((0,0),(16,16),(0,0))).astype('f')/48)[:,None]
    counts=[[peaks(h) for h in model(signal).square()[:,0].numpy()] for model in readers(home)]
    counts.append([regions(r>=24) for r in residual])
    observed=[]
    for i,p in enumerate(paths):
        with Image.open(p.parent.parent/'label'/p.name) as im:
            ids=set(np.unique(np.asarray(im)))
        if i==0:support=ids
        observed.append(len(ids-support))
    return dict(group=row['group'],counts=counts,visible_label_counts=observed)


def paired_summary(rows, initial_stock=0):
    views={'top':{},'bottom':{}}
    for r in rows:
        _,_,view,*parts=r['group'].split('/')
        views[view]['/'.join(parts)]=np.array(r['counts'])
    assert views['top'].keys()==views['bottom'].keys()
    results={}
    for view,scenes in views.items():
        other=views['bottom' if view=='top' else 'top']
        x=np.stack(list(scenes.values()))
        change=np.stack([np.stack([other[g][:,j:j+9]-v[:,1:10] for j in (0,1,2)],axis=-1) for g,v in scenes.items()])
        correct=change==np.array([-1,0,1])
        error=x[:,:,1:]-(np.arange(1,11)+initial_stock)
        results[view]=dict(sequences=len(x),exact=(error==0).mean((0,2)).tolist(),mae=abs(error).mean((0,2)).tolist(),
                           signed=correct.mean((0,2,3)).tolist(),by_change=correct.mean((0,2)).tolist(),
                           exact_by_stock=(error==0).mean(0).tolist())
    return results


def retaining(args):
    return ordinary(args,readers(args[0]))


def study(data,home):
    out=home/'quantity-real-insertions'
    m=json.loads((out/'source.json').read_text());report=dict(order=['original0','paired0','shuffled0','original1','paired1','shuffled1','RGB regions'])
    with ProcessPoolExecutor(6) as pool:
        for split in ('validation','test'):
            raw=list(pool.map(observe,[(data,home,r) for r in m if r['split']==split]))
            initial_stock=1 if split=='validation' else 0
            report[split]=dict(raw=raw,views=paired_summary(raw,initial_stock),initial_stock=initial_stock,relative_views=paired_summary(raw),relative_mask_agreement=float(np.mean([np.equal(r['visible_label_counts'],np.arange(11)) for r in raw])))
        for tag,bank,first in [('tile','quantity-density-tiles-794',2),('tray','quantity-density-tray-796',4)]:
            src=home/bank;ids=json.loads((src/'admission.json').read_text())['selected']
            raw=np.array(list(pool.map(retaining,[(home,src if tag=='tile' else src/'films',i,first) for i in ids])))
            report[tag]=raw.mean((0,3)).tolist()
    def passes(v,index):
        return v['exact'][index]>=.8 and v['signed'][index]>=.9 and v['exact'][index]-v['exact'][index+1]>=.15
    report['qualified']=all(passes(v,i) for v in report['test']['views'].values() for i in (1,4)) and all(row[1]>=row[0]-.05 for row in report['tray'])
    (out/'exam.json').write_text(json.dumps(report,indent=2))
    for split in ('validation','test'):
        print(split,report[split]['relative_mask_agreement'],[(k,v['exact'],v['signed']) for k,v in report[split]['views'].items()])
    print('retained',report['tray'],'qualified',report['qualified'])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('data',type=Path);p.add_argument('home',type=Path)
    a=p.parse_args();study(a.data,a.home)
