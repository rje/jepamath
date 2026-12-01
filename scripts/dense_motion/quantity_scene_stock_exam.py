"""Measure single-frame quantity and cross-view signed changes on disjoint physical layouts."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from dense_motion.quantity_real_insert_exam import paired_summary
from dense_motion.quantity_real_insert_source import read
from dense_motion.quantity_scene_stock import StockReader

ORDER=['aligned0','shuffled0','aligned1','shuffled1','area step fit','area level fit']


def networks(folder,arms=('aligned','shuffled')):
    nets=[]
    for seed in (0,1):
        for arm in arms:
            net=StockReader().eval()
            net.load_state_dict(torch.load(folder/f'{seed}-{arm}.pt',weights_only=True,map_location='cpu'))
            nets.append(net)
    return nets


@torch.inference_mode()
def evaluate(source,manifest,split,nets,slopes):
    rows=[r for r in manifest if r['split']==split]
    order=np.random.default_rng(1050).permutation(len(rows)*11)
    result=np.zeros((len(rows),len(nets)+2,11))
    areas=np.zeros((len(rows),11))
    refs=[read(source/r['frames'][0]) for r in rows]
    for i in order:
        g,k=divmod(int(i),11)
        rgb=read(source/rows[g]['frames'][k]);bg=refs[g]
        current,empty=torch.from_numpy(np.stack([rgb,bg])).permute(0,3,1,2).float().div(255).split(1)
        area=abs(rgb.astype('i2')-bg).max(-1).clip(0,48).mean()
        areas[g,k]=area
        for j,net in enumerate(nets):
            result[g,j,k]=(net(current,empty)-net(empty,empty)).item()
        result[g,-2:,k]=slopes*area
    raw=[dict(group=r['group'],counts=np.rint(values).astype(int).tolist(),scores=values.tolist(),area=area.tolist())
         for r,values,area in zip(rows,result,areas)]
    views=paired_summary(raw)
    for view in views:
        idx=[i for i,r in enumerate(rows) if r['group'].split('/')[2]==view]
        values=result[idx];inverse=np.diff(areas[idx])<0
        diffs=np.diff(values,axis=-1)
        # Aggregate over the matching scene and transition, treating each comparison once.
        gains=diffs.transpose(1,0,2)[:,inverse]
        views[view].update(inversions=int(inverse.sum()),inverse_sign=(gains>0).mean(1).tolist() if gains.shape[1] else [None]*len(ORDER),
                           unrounded_mae=abs(values[:,:,1:]-np.arange(1,11)).mean((0,2)).tolist())
    return dict(views=views,raw=raw)


def passes(result):
    return all(v['exact'][i]>=.8 and v['signed'][i]>=.9 and v['inverse_sign'][i] is not None
               and v['inverse_sign'][i]>=.8 and v['exact'][i]-max(v['exact'][i+1],v['exact'][4])>=.15-1e-10
               for v in result['views'].values() for i in (0,2))


def run(data,out):
    torch.set_num_threads(1)
    manifest=json.loads((out/'verified-table-files.json').read_text())
    area=json.loads((out/'table-area.json').read_text())
    train=np.array([r['area'] for r in area['stock'] if r['split']=='train'])
    slopes=np.array([area['slope'],(train*np.arange(11)).sum()/(train**2).sum()])
    nets=networks(out/'results')
    report=dict(order=ORDER,slopes=slopes.tolist())
    for split in ('train','validation','test'):
        if split=='test' and not passes(report['validation']):break
        report[split]=evaluate(data,manifest,split,nets,slopes)
        print(split,[(v,r['exact'],r['signed'],r['inverse_sign']) for v,r in report[split]['views'].items()],flush=True)
    report['development_pass']=passes(report['validation'])
    report['qualified']='test' in report and passes(report['test'])
    (out/'exam.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();run(a.source,a.out)
