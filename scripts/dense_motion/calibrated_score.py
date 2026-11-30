"""Isolate motion and appearance geometry under a fixed native candidate graph."""
import argparse,json
from pathlib import Path
from itertools import product
import numpy as np
import torch
from dense_motion.direction_curriculum_score import batch_scores
from dense_motion.appearance_lesson_score import scores as patch_scores
from dense_motion.appearance_lesson_fit import model
from dense_motion.binding_curves_fit import BindingModel
from dense_motion.assembly_score import components
from dense_motion.connector_viewpoint import SETTINGS
from dense_motion.common_motion_score import TOTALS,draws,describe


def score(root):
    home=root.parent;records={};systems={};gates={};effects={}
    rd=draws(4,16,428811)
    for s in (0,1):
        cells=[np.load(root/f'cell-{c}-{s}.npz') for c in range(4)]
        d={k:np.concatenate([z[k] for z in cells]) for k in cells[0].files}
        assert len(set(d['ids']))==len(d['ids'])==64 and np.all(d['ids']//1000000==428)
        records['ids']=d['ids']
        mot=BindingModel('raw').eval()
        mot.load_state_dict(torch.load(home/'assembly-lesson/results'/f'{s}-observed.pt',map_location='cpu',weights_only=True))
        app=model().eval()
        app.load_state_dict(torch.load(home/'connector-appearance/results'/f'{s}-full.pt',map_location='cpu',weights_only=True))
        motion=[batch_scores(mot,d[k])<.5 for k in ('x','rect_x')]
        appearance=[patch_scores(app,d[k],'full')<.5 for k in ('patch','rect_patch')]
        readers={'departure':d['targets'],'motion':motion[0],'appearance':appearance[0],'rect_motion':motion[1],'rect_appearance':appearance[1]}
        readers.update({f'both_{a}_{b}':motion[a]&appearance[b] for a,b in product((0,1),repeat=2)})
        for name,join in readers.items():
            offset=0;counts={}
            for i,q,t,m,w,n,npairs in d['rows']:
                keep=join[offset:offset+npairs]
                edges=d['edges'][offset:offset+npairs][keep]
                counts.setdefault((i,q,t,m),[]).append(components(n,edges)[0]);offset+=npairs
            assert offset==len(join)
            for (i,q,t,m),arr in counts.items():
                k=f'{s}_{i}_{q}_{t}_{m}_{name}'
                pred=records[k]=np.array(arr).reshape(64,4);hit=pred==TOTALS
                unit=[describe(pred[:,b]-pred[:,a]==1,rd) for a,b in ((0,1),(0,2),(1,3),(2,3))]
                systems[k]=dict(all_worlds=describe(hit.all(1),rd),direct=describe(hit.mean(1),rd),unit=unit)
                if i==0 and name.startswith('both_') and name!='both_0_0':np.testing.assert_array_equal(pred,records[f'{s}_0_{q}_{t}_{m}_both_0_0'])
        for q in (0,1):
            for t,m in SETTINGS:
                k=f'{s}_1_{q}_{t}_{m}_';ref=f'{s}_0_{q}_{t}_{m}_both_0_0'
                native=(records[k+'both_0_0']==TOTALS).all(1)
                original=(records[ref]==TOTALS).all(1)
                for a,b in product((0,1),repeat=2):
                    n=k+f'both_{a}_{b}';hit=(records[n]==TOTALS).all(1)
                    gain=effects[n+'_over_tilt_native']=describe(hit.astype(float)-native,rd)
                    transfer=effects[n+'_versus_reference']=describe(hit.astype(float)-original,rd)
                    v=systems[n]
                    gates[n]=bool(v['all_worlds'][0]>=.75 and v['direct'][0]>=.85 and all(u[0]>=.75 for u in v['unit'])
                                  and transfer[0]>=-.05 and (native.mean()>=.75 or gain[0]>=.1 and gain[1]>0))
    marker=np.concatenate([np.load(root/f'calibration-{c}.npz')['rms'] for c in range(4)])
    np.savez_compressed(root/'layouts.npz',**records)
    (root/'summary.json').write_text(json.dumps(dict(systems=systems,effects=effects,gates=gates,
                                     held_marker_rms=dict(mean=float(marker.mean()),max=float(marker.max()))),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();score(a.root)
