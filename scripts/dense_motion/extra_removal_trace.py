"""Check transfer separately on joined and separate pairs, including underrepresented views."""
import argparse,json
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch

from dense_motion.complementary_observations import unique_edges
from dense_motion.learn_directional_motion import features
from dense_motion.localized_probes import read
from dense_motion.passive_contact_score import load_reader


@torch.inference_mode()
def audit(root):
    home=root.parent;names=('uniform','control','extra');heads={}
    for s in (0,1):
        heads[s,'uniform']=load_reader(home/'selected-contact-lessons/results'/f'{s}-mixed_vector-8000.pt')
        for a in names[1:]:heads[s,a]=load_reader(root/'results'/f'{s}-{a}-8000.pt')
    tables=defaultdict(lambda:np.zeros((2,4),int))
    def add(key,y,pred):
        for label in (0,1):
            mask=y==label
            tables[key][label]+=[int(mask.sum()),*[(p[mask]==label).sum() for p in pred]]
    for s in (0,1):
        with np.load(root/'upload'/f'{s}.npz') as bank:
            for m in (0,1):
                for name,x,y in [('paired',bank['x'][:,m],bank['y']),('new',bank[f'e{m}'][:,0],bank[f'y{m}']),('control',bank[f'e{m}'][:,1],bank[f'y{m}'])]:
                    preds=[heads[s,a](torch.from_numpy(x)).numpy()>0 for a in names]
                    add(f'train_{s}_{m}_{name}',y,preds)
    for cell,rank in np.ndindex(4,16):
        ident=522000000+cell*200000+rank*1000;name=f'{ident}.pkl.gz'
        files=[home/f'removal-522-{m}'/name for m in ('radial','lateral')]
        if not all(p.exists() for p in files):
            assert all(p.exists() or p.with_name(f'{ident}.rejected').exists() for p in files)
            continue
        banks=[read(p) for p in files]
        assert banks[0]['starts']==banks[1]['starts']
        for key in banks[0]['rows']:
            s,q=key[:2]
            rows=[b['rows'][key] for b in banks]
            both=[unique_edges(r['start']) for r in rows]
            for m,r in enumerate(rows):
                seen=np.zeros(len(r['pair']),bool);matched=seen.copy()
                for pair,i in both[m].items():
                    seen[i]=True;matched[i]=pair in both[1-m]
                preds=[heads[s,a](torch.from_numpy(features(r))).numpy()>0 for a in names]
                for group,mask in [('matched',matched),('no_companion',seen&~matched),('no_start',~seen)]:
                    ok=mask&r['known']
                    add(f'held_{s}_{q}_{m}_{group}',~r['target'][ok],[p[ok] for p in preds])
    return dict(columns=['number','uniform_correct','control_correct','extra_correct'],rows=['separate','joined'],
                tables={k:v.tolist() for k,v in tables.items()})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args()
    (a.root/'transfer-trace.json').write_text(json.dumps(audit(a.root),indent=2)+'\n')
