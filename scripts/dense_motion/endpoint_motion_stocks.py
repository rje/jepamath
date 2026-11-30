"""Reconstruct tracked coordinates in the existing ordinary forward and reverse hidden-stock clips."""
import argparse
from pathlib import Path
import numpy as np
import torch
from dense_motion.temporal_connection_transfer import networks,visible_tracks,candidates,PAINTS,batch_scores

@torch.inference_mode()
def collect(root,c,panel):
    source=root.parent/('direction-balanced-stocks' if panel==470 else 'endpoint-confirmation-stocks')
    nets=[networks(root.parent/'mixed-paint-lesson',s,False) for s in (0,1)]
    for reverse in (False,True):
        part='reverse-stock-features' if reverse else 'stock-features'
        output=root/f'stock-{panel}'/part;output.mkdir(parents=True,exist_ok=True)
        banks=[dict(np.load(source/part/f'{c}-{s}.npz')) for s in (0,1)]
        paths=[[],[]];rows=[0,0];offs=[0,0]
        for ident in banks[0]['ids']:
            with np.load(source/'memory'/f'cell-{c}'/f'{ident}.npz') as data:
                z={k:data[k] for k in ('box','hopper','closed','empty')}
                for q,color in enumerate(PAINTS):
                    movie=data[color];z['movies']=movie[:,:,::-1].copy() if reverse else movie
                    for s,(det,mot,_) in enumerate(nets):
                        b=banks[s]
                        visits,_,xy=visible_tracks(z,det)
                        for o,loc in enumerate(visits):
                            n,pairs,x=candidates(loc,16);k=len(pairs);r=rows[s];sl=slice(offs[s],offs[s]+k)
                            np.testing.assert_array_equal(b['rows'][r],(ident,q,o,n,k));np.testing.assert_allclose(b['xy'][r],xy[o])
                            if k:
                                raw=np.asarray(x)
                                np.testing.assert_array_equal(b['pair'][sl],pairs)
                                np.testing.assert_array_equal(b['available'][sl],raw[:,:5,:2,2].all(2))
                                np.testing.assert_allclose(b['motion'][sl],batch_scores(mot,raw),rtol=2.e-5,atol=1.e-6)
                                paths[s].extend(raw[:,:5,:2,:2].copy())
                            rows[s]+=1;offs[s]+=k
        for s,b in enumerate(banks):
            assert len(b['rows'])==rows[s] and len(b['pair'])==offs[s]==len(paths[s])
            np.savez_compressed(output/f'{c}-{s}.npz',**b,geometry=paths[s])
        print(panel,c,reverse,offs,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('cell',type=int);p.add_argument('--panel',type=int,choices=(470,480),default=470)
    a=p.parse_args();collect(a.root,a.cell,a.panel)
