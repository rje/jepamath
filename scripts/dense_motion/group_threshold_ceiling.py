"""Enumerate all possible scalar join thresholds and preserve the actual physical group forecasts."""
import argparse,json
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from dense_motion.endpoint_motion_score import read,Reader,inputs
from dense_motion.departure_forecast_score import one_world
from dense_motion.assembly_score import components


def aggregate(curves):
    changes=defaultdict(int);initial=ceiling=zero=0
    for levels,ok in curves:
        initial+=int(ok[0]);ceiling+=int(ok.any())
        zero+=int(ok[np.searchsorted(levels,0,side='left')])
        for i,v in enumerate(np.diff(ok.astype(int))):
            if v:changes[float(levels[i])]+=v
    acc=best=initial;best_after=None
    for x,delta in sorted(changes.items()):
        acc+=delta
        if acc>best:best=acc;best_after=x
    return dict(cells=len(curves),zero=zero/len(curves),best_shared=best/len(curves),separate=ceiling/len(curves),best_after=best_after)


@torch.inference_mode()
def run(root):
    ref=json.loads((root/'branch-final.json').read_text())['systems'];out={};archive={}
    for s in (0,1):
        b=read(root.parent/'endpoint-motion-held/bank',s);model=Reader().eval()
        model.load_state_dict(torch.load(root/'results'/f'{s}-trajectory-8000.pt',weights_only=True,map_location='cpu'))
        x=inputs(b['features'],b['available'],b['geometry'])
        sc=torch.cat([model(v) for v in x.split(2048)]).numpy()
        world=defaultdict(list);off=reg=0
        for j,(ident,q,g,w,n,k,_) in enumerate(b['rows']):
            sl=slice(off,off+k);rr=slice(reg,reg+n);off+=k;reg+=n
            scores=sc[sl];p=b['pair'][sl];levels=np.unique(scores)
            ok=[]
            for v in np.r_[-np.inf,levels]:
                parts=components(n,p[scores<=v])[1]
                hit,_,_=one_world(parts,b['anchors'][j],b['owner'][j],b['region_area'][rr],b['cap_overlap'][rr],b['event_overlap'][rr],b['cap_area'][j],b['event_area'][j])
                ok.append(hit.all())
            world[ident,q,g].append((levels,np.array(ok)))
        by=defaultdict(list)
        for (ident,q,g),f in world.items():
            assert len(f)==8
            u=np.unique(np.concatenate([k for k,_ in f]))
            ok=np.stack([np.r_[v[0],v[np.searchsorted(k,u,side='right')]] for k,v in f]).all(0)
            by[q,g].append((u,ok))
        for (q,g),curves in by.items():
            d,regime=divmod(g,3);v=aggregate(curves);assert v['cells']==64
            assert abs(v['zero']-ref[f'{s}_{d}_{q}_{regime}_trajectory-8000']['complete'][0])<1e-9
            out[f'{s}_{q}_{g}']=v
            archive[f'{s}_{q}_{g}']=np.array([ok.any() for _,ok in curves])
        for d in (0,1):
            keys=[k for k in by if k[1]//3==d]
            total=aggregate([c for k in keys for c in by[k]]);total['condition_known']=float(np.mean([aggregate(by[k])['best_shared'] for k in keys]))
            out[f'{s}_{d}']=total
        out[f'{s}_all']=aggregate([c for f in by.values() for c in f])
    np.savez_compressed(root/'threshold-ceilings.npz',**archive)
    (root/'threshold-ceilings.json').write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);run(p.parse_args().root)
