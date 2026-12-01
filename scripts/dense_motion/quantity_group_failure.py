"""Identify the first failed stage on real group removals without scoring it as a pass."""
import argparse,json
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from scipy.ndimage import label,maximum_filter
from dense_motion.quantity_density_exam import load_model
from dense_motion.quantity_group_exam import partition
from dense_motion.quantity_group_lessons import tracks_from_maps


@torch.inference_mode()
def audit(home):
    root=home/'quantity-group-remains-refined';q=json.loads((root/'decision.json').read_text())
    torch.set_num_threads(1);rows=[]
    for ident in q['layouts']:
        with np.load(root/f'{ident}.npz') as z:
            for total in (6,8):
                frames=z[f'full{total}'];red=z[f'reduced{total}'];empty=z['empty']
                x=abs(frames.astype('i2')-empty).max(-1).clip(0,48).astype('f')/48
                for seed in range(2):
                    maps=load_model(home/'quantity-context-density','context',seed)(torch.tensor(x.reshape(-1,1,128,128))).square()[:,0].numpy().reshape(2,5,128,128)
                    for a,heat in enumerate(maps):
                        expected_remaining=label(abs(red[a,0].astype('i2')-empty).max(-1)>10,np.ones((3,3)))[1]
                        expected=total-expected_remaining
                        counts=[label((f>=.4)&(maximum_filter(f,5)==f),np.ones((3,3)))[1] for f in heat]
                        tracks=tracks_from_maps(heat,refine=True)
                        groups=partition(home/'quantity-group-lessons',tracks,seed,'observed')
                        status='correct';sizes=[] if groups is None else np.bincount(groups).tolist()
                        if len(set(counts))>1:status='inconsistent detections'
                        elif counts[0]!=total:status='wrong stable count'
                        elif len(set(sizes))!=1:status='unequal inferred groups'
                        elif sizes[0]!=expected:status='wrong equal group size'
                        rows.append(dict(ident=ident,total=total,arm=a,seed=seed,status=status,counts=counts,sizes=sizes,physical_size=expected))
    d=dict(rows=rows,summary=[dict(seed=s,total=n,occurrences=dict(Counter(r['status'] for r in rows if r['seed']==s and r['total']==n))) for s in (0,1) for n in (6,8)])
    (root/'stage-trace.json').write_text(json.dumps(d,indent=2)+'\n')
    print(d['summary'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path);audit(p.parse_args().home.resolve())
