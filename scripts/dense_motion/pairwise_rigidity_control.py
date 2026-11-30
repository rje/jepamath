"""Score an earlier locked two-track rigidity rule together with the original patch reader."""
import argparse,json
from pathlib import Path
from itertools import product
import numpy as np
import torch
from dense_motion.rigid_distance import variation
from dense_motion.chain_length_score import read,patch_scores,model,layouts,measure,draws,describe
from dense_motion.branching_score import grouped


def run(root):
    home=root.parent;lock=json.loads((home/'approaching-caps/distance-lock.json').read_text())
    stats={};gates={};records={}
    for panel,folder in ((436,'chain-length'),(437,'branching-assemblies'),(438,'matched-expansion')):
        rd=draws(4,16,panel*1000+(733 if panel==436 else 363))
        for s in (0,1):
            b=read(home/folder/'held',s);app=model().eval()
            app.load_state_dict(torch.load(home/'chain-length/start'/f'{s}-appearance.pt',weights_only=True,map_location='cpu'))
            eligible=variation(b['x'])<=lock[str(s)]['threshold']
            votes=eligible & (patch_scores(app,b['patch'],'full')<.5)
            if panel==436:counts=layouts(b,votes)
            else:
                data=grouped(b,votes,panel)
                counts={(q,t,g):data[:,q,t,g] for q,t,g in product((0,1),((1,) if panel==438 else (0,1)),range(3))}
            for (q,t,g),p in counts.items():
                key=f'{panel}_{s}_{q}_{t}_{g}';records[key]=p
                n=g if panel==436 else 4
                v,gates[key]=measure(p,n,rd)
                if panel==438:
                    truth=1+np.array(list(product((0,1),repeat=3))).sum(1)
                    hit=p[:,1:]==truth[1:];v['multi_joint']=describe(hit.all(1),rd);v['multi_direct']=describe(hit.mean(1),rd)
                    delta=describe(hit.all(1).astype(float)-(data[:,q,1,0,1:]==truth[1:]).all(1),rd)
                    v['vs_reference']=delta
                    gates[key]=bool(v['multi_joint'][0]>=.75 and v['multi_direct'][0]>=.85 and min(u[0] for u in v['units'][3:])>=.75 and delta[0]>=-.05)
                stats[key]=v
    np.savez_compressed(root/'layouts.npz',**records)
    (root/'summary.json').write_text(json.dumps(dict(systems=stats,gates=gates,thresholds=lock),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);run(p.parse_args().root)
