"""Test paired changes to real camera pose against the reference renderer."""
import argparse,json
from pathlib import Path
import numpy as np
from dense_motion.connector_viewpoint import VIEWS
from dense_motion.common_motion_score import TOTALS,draws,describe


def summarize(root,tag):
    arrays=[np.load(root/v/f'{tag}-layouts.npz') for v in VIEWS]
    reports=[json.loads((root/v/f'{tag}-results.json').read_text()) for v in VIEWS]
    rd=draws(4,16,427811)
    effects={};gates={}
    for i,v in enumerate(VIEWS[1:],1):
        np.testing.assert_array_equal(arrays[0]['ids'],arrays[i]['ids'])
        for k,values in reports[i]['systems'].items():
            hit=(arrays[i][k]==TOTALS).all(1)
            ref=(arrays[0][k]==TOTALS).all(1)
            key=v+'_'+k
            change=effects[key]=describe(hit.astype(float)-ref,rd)
            gates[key]=bool(change[0]>=-.05 and reports[i]['gates'][k])
    exclusions=[json.loads((root/f'render-{c}.json').read_text()) for c in range(4)]
    (root/f'{tag}-summary.json').write_text(json.dumps(dict(effects=effects,gates=gates,excluded=exclusions),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('tag');a=p.parse_args();summarize(a.root,a.tag)
