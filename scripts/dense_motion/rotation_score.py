from pathlib import Path
import argparse,json
import numpy as np
import torch
from dense_motion.one_removal_fit import model,reverse
from dense_motion.rotation_fit import ARMS,orient,read_bank
from dense_motion.rotation_pack import MODES
from learned_contributions.evaluate import draws
from motion_grouping.analyze import describe


@torch.inference_mode()
def run(root):
    bank=read_bank(root/'held')
    assert len(set(bank['ids']))==64 and np.all(bank['ids']//1000000==402)
    rd=draws(4,16,402301)
    systems={};gates={};effects={};raw={}
    for s in (0,1):
        hit={}
        for mode in MODES:
            x=bank[f'{s}_{mode}'];valid=(x[...,4]==1).all((1,2))
            systems[f'{s}_{mode}_coverage']=describe(valid,rd)
            for arm in ARMS:
                key=f'{s}_{mode}_{arm}'
                net=model()
                net.load_state_dict(torch.load(root/'results'/f'{s}-{arm}.pt',weights_only=True,map_location='cpu'))
                net.eval()
                xx=orient(x) if arm.startswith('bearing') else x
                v=torch.tensor(xx.reshape(-1,9,5),dtype=torch.float32)
                p=((net(v)+net(reverse(v))).numpy()*.5).reshape(64,2)
                raw[key]=p
                correct=abs(p-[0,1])<.5
                joint=hit[mode,arm]=correct.all(1)
                delta=p[:,1]-p[:,0]
                d=systems[key]={k:describe(h,rd) for k,h in [('joint',joint),('rigid',correct[:,0]),('loose',correct[:,1]),('contrast',abs(delta-1)<.5),('mean_difference',delta),('mean_rigid',p[:,0]),('mean_loose',p[:,1])]}
                gates[key]=bool(d['joint'][0]>=.85 and d['contrast'][0]>=.85)
            for name,a,b in [('raw_gain','raw_mixed','raw_plain'),('bearing_gain','bearing_mixed','bearing_plain'),('prior_gain','bearing_plain','raw_plain')]:
                effects[f'{s}_{mode}_{name}']=describe(hit[mode,a].astype(float)-hit[mode,b],rd)
        gain=effects[f'{s}_rotation_raw_gain'];retain=effects[f'{s}_ordinary_raw_gain']
        gates[f'{s}_data_effect']=bool(gain[0]>=.2 and gain[1]>0 and retain[1]>-.05)
    np.savez_compressed(root/'predictions.npz',**raw)
    (root/'summary.json').write_text(json.dumps(dict(systems=systems,gates=gates,effects=effects),indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path)
    run(p.parse_args().root)
