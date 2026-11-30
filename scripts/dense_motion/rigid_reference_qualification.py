"""Inspect the motion-only ceiling and the untrained intervention before a new rental."""
import argparse,json
from itertools import product
from pathlib import Path
import numpy as np
import torch
from dense_motion.turn_nudge_score import grouped,read,model,patch_scores,batch_scores,TRUTH
from dense_motion.rigid_reference_fit import network


def qualify(root):
    home=root.parent;turn=home/'turn-nudge'
    shape=json.loads((turn/'final.json').read_text())['gates']
    memberships=json.loads((home/'departure-forecast/final.json').read_text())['gates']
    lengths=json.loads((home/'five-cap-transfer/final.json').read_text())['gates']
    open_conditions={}
    for s in (0,1):
        branch=[shape[f'{s}_graphs_{q}_{t}_2_both_transfer'] for q,t in product((0,1),repeat=2)]
        movement=[shape[f'{s}_expansion_{q}_1_2_both_transfer'] for q in (0,1)]
        identity=[memberships[f'{s}_{q}_{g}_both'] for q,g in product((0,1),range(5))]
        longer=[lengths[f'{s}_{q}_{t}_5_both'] for q,t in product((0,1),repeat=2)]
        open_conditions[s]=sum(not ok for ok in (*branch,*movement,*identity,*longer))
    rec={};reference=np.load(turn/'final-layouts.npz')
    for s in (0,1):
        w=torch.load(turn/'results'/f'{s}-both.pt',map_location='cpu',weights_only=True)
        raw=network('ordinary',w['motion']).eval();adjusted=network('centered',w['motion']).eval()
        app=model().eval();app.load_state_dict(w['appearance'])
        for kind in ('graphs','expansion'):
            exp=kind=='expansion';b=read(turn/kind,s);a=patch_scores(app,b['patch'],'full')<.5
            masks=dict(original=(batch_scores(raw,b['x'])<.5)&a,
                       unfitted=(batch_scores(adjusted,b['x'])<.5)&a,
                       ideal_motion=(b['y']==0)&a)
            totals={k:grouped(b,v,440,partial=exp) for k,v in masks.items()}
            for q,t in product((0,1),((1,) if exp else (0,1))):
                key=f'{s}_{kind}_{q}_{t}';sl=slice(1,None) if exp else slice(None)
                np.testing.assert_array_equal(totals['original'][:,q,t,2],reference[key+'_2_both'])
                rec[key]={k:int((v[:,q,t,2,sl]==TRUTH[sl]).all(1).sum()) for k,v in totals.items()}
    available=any(v['ideal_motion']>v['original'] for v in rec.values())
    changed=any(v['unfitted']!=v['original'] for v in rec.values())
    go=any(open_conditions.values()) and available and changed
    (root/'qualification.json').write_text(json.dumps(dict(remaining=open_conditions,layout_scores=rec,qualified=go),indent=2)+'\n')
    return go


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path)
    if not qualify(p.parse_args().root):raise SystemExit('The registered motion-only comparison is not warranted.')
