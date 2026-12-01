"""Assess data diversity and localized teaching on the same frozen physical splits."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from dense_motion.quantity_scene_stock_exam import networks,evaluate
from dense_motion.quantity_one_real_effect import study as isolated_effect


def study(data,out):
    torch.set_num_threads(1)
    base=out.parent/'quantity-real-stock'
    manifest=json.loads((base/'verified-table-files.json').read_text())
    slopes=np.array(json.loads((base/'exam.json').read_text())['slopes'])
    report=dict(order=['local0','ordinary0','local1','ordinary1','area step fit','area level fit'],arms={})
    pending=[];all_models=[];names=[]
    for n in (7,19):
        nets=networks(out/'results',(f'{n}-local',f'{n}-ordinary'))
        all_models.extend(nets)
        names.extend(f'{n}-{a}{s}' for s in (0,1) for a in ('local','ordinary'))
        arm={}
        for split in ('train','validation'):
            arm[split]=evaluate(data,manifest,split,nets,slopes)
        passed=[]
        for offset in (0,1):
            passed.append(all(r['exact'][i]>=.8 and r['signed'][i]>=.9 and r['inverse_sign'][i] is not None and r['inverse_sign'][i]>=.8
                              for r in arm['validation']['views'].values() for i in (offset,2+offset)))
        arm['pass_local_ordinary']=passed
        report['arms'][n]=arm
        for offset,ok in enumerate(passed):
            if ok:pending.append((n,offset,[nets[offset],nets[2+offset]]))
    # Only eligible checkpoints may see new physical acquisitions.
    for n,offset,nets in pending:
        scores=evaluate(data,manifest,'test',nets,slopes)
        scores['order']=['seed0','seed1','area step fit','area level fit']
        report['arms'][n]['independent_'+('local' if offset==0 else 'ordinary')]=scores
    report['any_development_pass']=bool(pending)
    (out/'exam.json').write_text(json.dumps(report,indent=2))
    effects=isolated_effect(data,out,all_models,names,base/'verified-table-files.json')
    (out/'one-effect.json').write_text(json.dumps(effects,indent=2))
    print({n:v['pass_local_ordinary'] for n,v in report['arms'].items()})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('data',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
    study(a.data,a.out)
