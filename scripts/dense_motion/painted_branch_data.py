"""Fresh paired-paint branches and physical foils with evaluator-only disappearance masks."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from dense_motion.conditional_image_data import BLUE
from dense_motion.departure_forecast_data import build_chain,queries,Reject
from dense_motion.near_pair_film import film,window


def render(root,c):
    directory=root/f'cell-{c}';directory.mkdir(exist_ok=True,parents=True)
    ids=[];bad=Counter()
    for rank in range(16):
        for at in range(1000):
            ident=451000000+c*200000+rank*1000+at
            try:
                archive={}
                for q,paint in enumerate((None,BLUE)):
                    foil,_=film(ident,c,rank,paint_override=paint)
                    archive['foil_keep']=window(foil)
                    for name in ('near','rigid'):
                        archive[f'{q}_{name}_im']=foil[name][0,0]
                        archive[f'{q}_{name}_masks']=foil[name+'_masks']
                    for t in (0,1):
                        z=build_chain(ident,c,rank,.85,bool(t),4,graph='branch',cap_evidence=True,paint_override=paint)
                        coords,owner,events=zip(*[queries(z,w) for w in range(8)])
                        prefix=f'{q}_{t}_'
                        for k in ('movies','cap_masks','empty','box','hopper'):archive[prefix+k]=z[k]
                        archive[prefix+'coords']=np.stack(coords);archive[prefix+'owner']=np.stack(owner);archive[prefix+'events']=np.stack(events)
                        for w in range(8):archive[prefix+f'depart{w}']=z['departures'][w]
                        if q:np.testing.assert_array_equal(archive[f'0_{t}_owner'],archive[prefix+'owner'])
                break
            except Reject as e:bad[str(e)]+=1
        else:raise RuntimeError((c,rank,bad))
        ids.append(ident);np.savez_compressed(directory/f'{ident}.npz',**archive)
        print(c,rank,ident,sum(bad.values()),flush=True)
    (directory/'manifest.json').write_text(json.dumps(dict(ids=ids,rejected=bad))+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('cell',type=int)
    a=p.parse_args();render(a.root,a.cell)
