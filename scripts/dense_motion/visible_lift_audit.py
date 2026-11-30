"""Diagnose the exact missing physical checks on the fixed 483M pilot, without dropping layouts."""
from pathlib import Path
from itertools import product
import argparse,json
import numpy as np
from dense_motion.visible_connector_pilot import settings,coatings,build_chain,queries,Reject

def run(root):
    report=[];accepted=0
    for c in range(4):
        b=np.load(root/f'{c}.npz')
        for rank,ident in enumerate(b['ids']):
            rows=b['world'][(b['world'][:,0]==ident)&(b['world'][:,1]==0)]
            n=int(rows[0,5]);paint=settings(c+101,rank,n,False)
            if rows[:,7].all():
                accepted+=1;continue
            for q,coat in enumerate(coatings(int(ident),c,rank,False)):
                group=rows[(rows[:,2]==q)&(rows[:,7]==0)]
                if not len(group):continue
                z=build_chain(int(ident),c,rank,(.85,1.15)[(rank//2+c)%2],False,n,graph=('bend','branch')[(rank+c)%2] if n==4 else None,
                             nudge=False,cap_evidence=True,track_evidence=True,end_departures=True,paint_override=paint,link_paint=coat)
                for _,_,_,d,w,*_ in group:
                    obs=z if not d else dict(z,movies=z['movies'][:,::-1].copy(),departures=z['end_departures'],cap_masks=z['track_masks'][:,-1])
                    try:queries(obs,int(w))
                    except Reject as exc:reason=str(exc)
                    else:raise AssertionError('held failure did not reproduce')
                    caps=obs['cap_masks'][int(w)];coords=[]
                    for mask in caps:
                        yx=np.argwhere(mask);coords.append(yx[((yx-yx.mean(0))**2).sum(1).argmin()])
                    gone=abs(obs['movies'][int(w),0].astype(np.int16)-obs['departures'][int(w)]).max(-1)>10
                    changed=gone[:,tuple(np.asarray(coords).T)[0],tuple(np.asarray(coords).T)[1]]
                    frac=(gone[:,None]&caps).sum((2,3))/caps.sum((1,2))
                    report.append(dict(id=int(ident),camera=c,coat=q,direction=int(d),world=int(w),reason=reason,
                                       center_removals=changed.sum(0).tolist(),min_own=float(frac[changed].min()) if changed.any() else None,
                                       max_other=float(frac[~changed].max()) if (~changed).any() else None,
                                       counts_by_cap=caps.sum((1,2)).tolist()))
    (root/'physical-audit.json').write_text(json.dumps(dict(completely_verified=accepted,failures=report),indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);run(p.parse_args().root)
