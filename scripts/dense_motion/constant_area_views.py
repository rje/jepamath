"""Freeze learned readers and remove each ordinary companion movie on the same layouts."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from dense_motion.constant_area_fit import PairReader
from dense_motion.two_weak_probes import components


@torch.inference_mode()
def assess(root):
    primary=json.loads((root/'534-score.json').read_text());threshold=json.loads((root/'quality.json').read_text())['threshold']
    heads={}
    for s in (0,1):
        for a in ('direction','distance'):
            h=PairReader();h.load_state_dict(torch.load(root/'results'/f'{s}-{a}.pt',weights_only=True,map_location='cpu'));heads[s,a]=h.eval()
    seen=np.zeros((64,2,3,3),bool)
    for j,path in enumerate(sorted((root/'films-534').glob('*.npz'))):
        with np.load(path) as d:
            truth=d['ref'];pairs=d['pairs']
            for t,suffix in enumerate(('', '0','1')):
                for s in (0,1):
                    edges=[heads[s,a](torch.from_numpy(d[k+suffix])).numpy()>0 for a,k in [('direction','x'),('distance','distance')]]+[d['score'+suffix]<=threshold]
                    for a,candidates in enumerate(edges):
                        good=True
                        for ref,joins in zip(truth,candidates):
                            _,g=components(len(ref),pairs[joins])
                            good &= np.array_equal(g[:,None]==g[None,:],ref[:,None]==ref[None,:])
                        seen[j,s,a,t]=good
    boot=np.random.default_rng(534).integers(64,size=(10000,64));summ={}
    for s in range(2):
        for a,idx in enumerate((0,1,3)):
            vals=seen[:,s,a];assert vals[:,0].sum()==primary['systems'][str(s)]['complete'][idx]
            joint=vals[:,1:].all(1);diff=joint.astype(int)-vals[:,0]
            summ[f'{s}_{a}']=dict(complete=[*vals.sum(0).tolist(),int(joint.sum())],joint_minus_usual=[int(diff.sum()),*np.quantile(diff[boot].sum(1),[.025,.975]).tolist()])
    return dict(panel=534,arms=['direction','distance','threshold'],presentations=['two_turns','first_only','other_only','both_single_presentations'],systems=summ)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args()
    (a.root/'534-single-views.json').write_text(json.dumps(assess(a.root),indent=2)+'\n')
