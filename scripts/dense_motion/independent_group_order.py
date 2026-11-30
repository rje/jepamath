"""Confirm the ordering potential of the removal-trained head on a new 523M panel."""
import argparse,json
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
import numpy as np
import torch

from dense_motion.extra_removal_score import assess as ordinary
from dense_motion.count_or_membership import assess as diagnose


def check(root):
    home=root.parent
    z=ordinary(root,panel=523,source_prefix='order',weights=home/'additional-removal-lessons/results')
    (root/'final.json').write_text(json.dumps(z,indent=2)+'\n')
    def run(pair):
        m,a=pair
        out=diagnose(root,523,a,m)
        (root/f'{m}-{a}.json').write_text(json.dumps(out,indent=2)+'\n')
        return (m,a),out
    with ThreadPoolExecutor(4) as pool:
        results=dict(pool.map(run,product(('radial','lateral'),('uniform','control','extra'))))
    extra=results['lateral','extra']['stats']
    good=min(v['verified'] for v in z['results'].values())>=61 and z['matched']>=61
    for s in (0,1):
        v=extra[f'{s}_1']
        good &= v['true_count']>=48 and v['true_count']-v['original']>=6 and all(a[1]-a[2]>=.20 for a in v['four_parts'].values())
    with np.load(root/'523-lateral-extra.npz') as a,np.load(root/'523-lateral-control.npz') as b:
        np.testing.assert_array_equal(a['ids'],b['ids'])
        diff=np.stack([a[f'{s}_1'][:,2]-b[f'{s}_1'][:,2] for s in range(2)])
        joint=diff.mean(0);bs=np.random.default_rng(523).integers(64,size=(10000,64))
        ci=np.quantile(joint[bs].sum(1),[.025,.975]).tolist()
        gains=diff.sum(1).tolist()
    absolute=all(v['true_count']>=48 for m in ('radial','lateral') for v in results[m,'extra']['stats'].values())
    return dict(verified={m:v['verified'] for m,v in z['results'].items()},eligible_for_stopping=bool(good),gains_vs_matched=gains,
                mean_gain_interval=[float(joint.sum()),*ci],attribution=bool(min(gains)>=0 and ci[0]>0),all_oracles_reach_48=absolute)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args()
    (a.root/'decision.json').write_text(json.dumps(check(a.root),indent=2)+'\n')
