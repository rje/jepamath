"""Evaluate a qualified point readout at the original six-cap/two-pose tolerance."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from dense_motion.center_readout_score import locations,counts,model,draws,describe

@torch.inference_mode()
def measure(home,c):
    train=home/'repaint-centers'
    cal=json.loads((home/'center-readout-481/thresholds.json').read_text())
    z=np.load(home/'close-pair-paint/held'/f'{c}.npz')
    imgs=z['frames'].reshape(-1,128,128,3);truth=z['truth'].reshape(-1,6,2);keep=z['keep']
    out={}
    for s in (0,1):
        net=model().eval();net.load_state_dict(torch.load(train/'results'/f'{s}-varied-2000.pt',weights_only=True,map_location='cpu'))
        for start in range(0,len(imgs),32):
            probs=net(torch.from_numpy(imgs[start:start+32]))[:,0].sigmoid().numpy()
            for j,prob in enumerate(probs,start):
                for rule in ('peak','centroid'):
                    pts=locations(prob,keep[j//12],rule,cal[str(s)][rule]['threshold'])
                    out.setdefault(f'{s}_{rule}',[]).append(counts(pts,truth[j],4))
    out={k:np.array(v).reshape(16,6,2,2) for k,v in out.items()};np.savez_compressed(home/'center-readout-482'/f'legacy-{c}.npz',ids=z['ids'],paints=z['paints'],**out)

def score(home):
    root=home/'center-readout-482'
    folds=[np.load(root/f'legacy-{c}.npz') for c in range(4)]
    stats={};rd=draws(4,16,450883)
    for s in (0,1):
        for rule in ('peak','centroid'):
            a=np.concatenate([f[f'{s}_{rule}'] for f in folds])
            for i,p in enumerate(folds[0]['paints']):
                joint=((a[:,i,:,0]==6)&(a[:,i,:,1]==0)).all(1)
                stats[f'{s}_{rule}_{p}']=describe(joint,rd)
    (root/'legacy.json').write_text(json.dumps(stats,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path);p.add_argument('--cell',type=int);a=p.parse_args()
    if a.cell is None:score(a.home)
    else:measure(a.home,a.cell)
