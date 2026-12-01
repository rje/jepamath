"""Evaluate the two resize arms with the frozen real and equal-material comparisons."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from dense_motion.quantity_scene_stock_exam import networks,evaluate
from dense_motion.quantity_complete_panels import audit as panels
from dense_motion.quantity_stock_equal_material import audit as material
from dense_motion.quantity_stock_foreground import run as foreground

ORDER=['conserve0','control0','conserve1','control1']


def scene_pass(views):
    return all(r['exact'][i]>=.8 and r['signed'][i]>=.9 and r['inverse_sign'][i] is not None and r['inverse_sign'][i]>=.8
               and r['exact'][i]-r['exact'][i+1]>=.1-1e-10 for r in views.values() for i in (0,2))


def study(data,out):
    torch.set_num_threads(1)
    m=json.loads((out/'verified-table-files.json').read_text())
    base=json.loads((out.parent/'quantity-real-stock/exam.json').read_text())
    slopes=np.array(base['slopes'])
    nets=networks(out/'results',('conserve','control'))
    result=dict(order=ORDER+['area step fit','area level fit'])
    for split in ('train','validation'):
        result[split]=evaluate(data,m,split,nets,slopes)
    p=panels(data,out,nets,'validation')
    conservation={}
    for v in ('top','bottom'):
        raw=np.array([r['pred'] for r in p['rows'] if '/'+v+'/' in r['group'] and r['stock']>0])
        conservation[v]=(np.rint(raw[:,:,0])==np.rint(raw[:,:,2])).mean(0).tolist()
    p.update(order=ORDER,conservation_by_camera=conservation)
    (out/'held-panels.json').write_text(json.dumps(p,indent=2))
    cut=material(data,out,nets,ORDER);(out/'material.json').write_text(json.dumps(cut,indent=2))
    foreground(data,out,nets,ORDER)
    result.update(natural_pass=scene_pass(result['validation']['views']),material_pass=cut['qualified'],
                  panel_pass=all(r[i]>=.9 for r in conservation.values() for i in (0,2)))
    result['development_pass']=result['natural_pass'] and result['material_pass'] and result['panel_pass']
    if result['development_pass']:result['test']=evaluate(data,m,'test',nets,slopes)
    (out/'exam.json').write_text(json.dumps(result,indent=2))
    print(result['development_pass'],result['validation']['views'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();study(a.source,a.out)
