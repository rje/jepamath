"""Check local motion evidence on paired scenes whose signed separations cancel."""
import argparse,json
from itertools import product
from pathlib import Path
import numpy as np
import torch
from dense_motion.direction_curriculum_score import read_clips,tally,batch_scores,model,ARMS,variation,draws,describe

def score(root):
    home=root.parent
    ref=json.loads((home/'approaching-caps/distance-lock.json').read_text())
    rd=draws(4,16,415337);data={};effects={};gates={};rows={};expected_ids=None
    for s,n in product((0,1),(2,3)):
        worlds=np.array(list(product((0,1),repeat=n)))
        truth=n+worlds.sum(1)
        second=3 if n==2 else 6
        assert truth[second]-truth[0]==2
        nets={}
        for a in (*ARMS,'frozen'):
            path=(home/'crowded-binding/results'/f'{s}-context_future.pt' if a=='frozen' else
                  home/'direction-curriculum/results'/f'{s}-{a}.pt')
            net=model().eval();net.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
            nets[a]=net
        by_mode={}
        for mode in ('outward','inward','opposed'):
            ids,blocks,x=read_clips(root/mode,False,s,n,415)
            if expected_ids is None:expected_ids=ids
            np.testing.assert_array_equal(ids,expected_ids)
            pred={a:tally(batch_scores(net,x),blocks,n) for a,net in nets.items()}
            pred['distance']=tally(variation(x),blocks,n,ref[str(s)]['threshold'],True)
            by_mode[mode]={}
            for arm,p in pred.items():
                k=f'{s}_{n}_{mode}_{arm}';rows[k]=p
                hit=p==truth
                joint=by_mode[mode][arm]=hit.all(1).astype(float)
                v=data[k]=dict(all_worlds=describe(joint,rd),direct=describe(hit.mean(1),rd),
                               both_contrast_endpoints=describe(hit[:,[0,second]].all(1),rd),
                               plus_two=describe(p[:,second]-p[:,0]==2,rd))
                contrasts=[]
                for j,w in enumerate(worlds):
                    for bit in np.flatnonzero(w==0):
                        i=j+2**(n-bit-1)
                        ci=describe(p[:,i]-p[:,j]==1,rd);v[f'unit_{j}_{i}']=ci;contrasts.append(ci[0])
                if mode=='opposed' and arm in ARMS:
                    gates[k]=v['all_worlds'][0]>=.75 and v['direct'][0]>=.85 and min(contrasts)>=.75
                    gates[k+'_compensating_pair']=v['both_contrast_endpoints'][0]>=.85 and v['plus_two'][0]>=.85
        for m in ('outward','inward'):
            for arm,joint in by_mode['opposed'].items():
                effects[f'{s}_{n}_{arm}_opposed_minus_{m}']=describe(joint-by_mode[m][arm],rd)
    np.savez_compressed(root/'layouts.npz',ids=expected_ids,**rows)
    (root/'summary.json').write_text(json.dumps(dict(systems=data,effects=effects,gates=gates),indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);score(p.parse_args().root)
