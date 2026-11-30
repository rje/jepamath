"""Paired changes in all-world success and wrong cross-group binding on matched layouts."""
import argparse,json
from pathlib import Path
import numpy as np
from dense_motion.two_groups_score import run
from learned_contributions.evaluate import draws
from motion_grouping.analyze import describe

def score(root):
    data={}
    for mode in ('common','apart'):
        run(root/mode,408)
        data[mode]=np.load(root/mode/'layouts.npz')
    a,b=data['common'],data['apart']
    assert np.array_equal(a['ids'],b['ids'])
    rd=draws(4,16,408311)
    effects={};gates={}
    for s in (0,1):
        for d in ('close','distant'):
            prefix=f'{s}_{d}'
            k=f'{prefix}_mixed'
            delta=lambda z: (z[k]==[2,3,3,4]).all(1).astype(float)
            gain=effects[k+'_all_worlds_gain']=describe(delta(b)-delta(a),rd)
            change=effects[k+'_cross_merge_change']=describe((b[prefix][:,:,3]-a[prefix][:,:,3]).mean(1),rd)
            if d=='close':gates[str(s)]=gain[0]>=.20 and gain[1]>0 and change[0]<0
    (root/'effects.json').write_text(json.dumps(dict(effects=effects,gates=gates),indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    score(p.parse_args().root)
