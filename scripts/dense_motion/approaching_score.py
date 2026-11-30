"""Test paired direction transfer while preserving magnitude and geometry."""
import argparse,json
from pathlib import Path
from itertools import product
import numpy as np
from dense_motion.third_group_score import run
from learned_contributions.evaluate import draws
from motion_grouping.analyze import describe

def score(root):
    reference=json.loads((root/'distance-lock.json').read_text())
    banks={}
    for mode in ('outward','inward'):
        run(root/mode,412,reference)
        banks[mode]=np.load(root/mode/'layouts.npz')
    a,b=banks['outward'],banks['inward']
    assert np.array_equal(a['ids'],b['ids'])
    rd=draws(4,16,412351);out={};gates={}
    for s in (0,1):
        for n in (2,3):
            truth=n+np.array(list(product((0,1),repeat=n))).sum(1)
            for arm in ('pair_future','context_future','context_shuffled','rigid_distance','mixed'):
                k=f'{s}_{n}_{arm}';ai=a[k]==truth;bi=b[k]==truth
                v=out[k]=dict(all_worlds=describe(bi.all(1).astype(float)-ai.all(1),rd),
                              direct=describe(bi.mean(1)-ai.mean(1),rd))
                if arm.endswith('future'):gates[k]=v['all_worlds'][0]>=-.05
    (root/'effects.json').write_text(json.dumps(dict(effects=out,gates=gates),indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);score(p.parse_args().root)
