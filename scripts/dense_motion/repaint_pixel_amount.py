"""Compare fixed-pixel change with local foreground amount and spatially sorted color."""
from concurrent.futures import ProcessPoolExecutor
import argparse
import json
from pathlib import Path

import numpy as np
from dense_motion.appearance_lesson_data import LONG
from dense_motion.repaint_forecast_pixels import readings
from dense_motion.repaint_folded_transfer import load_rows


def scores(raw):
    change=[]
    for take in (LONG[0]<=-.32,LONG[0]>=.32):
        region=raw[...,take].reshape(*raw.shape[:3],-1)
        mass=np.abs(region).mean(-1)
        area=np.abs(mass-mass[:,2:3]).mean(2)
        sorted_values=np.sort(region,axis=-1)
        distance=np.abs(sorted_values-sorted_values[:,2:3]).mean((2,3))
        change.append(np.stack((area,distance),axis=-1))
    per_frame=np.mean(change,axis=0)
    extra=per_frame[:,3:].mean(1)-per_frame[:,:2].mean(1)
    return np.column_stack((readings(raw)[0],extra))


def one(root,p,path):
    with np.load(path) as data:
        keys=data['keys'];active=data['active'];visible=data['visible']
        native=data['motion'];scalar=scores(data['raw'])
    archive=load_rows(root.parent/'repaint-folded-teaching'/str(p)/f'{path.stem}.pkl.gz')
    cells={}
    for g,s,q in np.ndindex(2,2,2):
        obs=[]
        for t in range(2):
            take=(keys[:,:4]==[g,s,q,t]).all(1)
            rows=[np.flatnonzero(take&(keys[:,4]==w)) for w in range(8)]
            tr=[np.diff(archive[g,0,q,t,s,0,w]['tr'])!=0 for w in range(8)]
            for a in range(8):
                for b in range(a+1,8):
                    if np.sum(tr[a]!=tr[b])!=1:continue
                    v,w=rows[a],rows[b]
                    np.testing.assert_array_equal(keys[v,5:],keys[w,5:])
                    yes=active[v];other=active[w]
                    for j in np.flatnonzero(np.isfinite(yes)&np.isfinite(other)&(yes!=other)):
                        split,join=(v[j],w[j]) if yes[j]==0 else (w[j],v[j])
                        value=np.full(3,.5)
                        if visible[split] and visible[join]:
                            diff=scalar[split]-scalar[join]
                            value=(diff>0).astype(float)+.5*(diff==0)
                        obs.append((value,native[split]>0 or native[join]<=0))
        all_values=[v for v,_ in obs];hard=[v for v,h in obs if h]
        cells[g,s,q]=(np.mean(all_values,axis=0) if all_values else np.full(3,.5),
                      np.mean(hard,axis=0) if hard else None)
    return cells


def run(root):
    base=json.loads((root/'result.json').read_text());banks={};ok=True
    for p in (612,614):
        paths=sorted((root/str(p)).glob('*.npz'))
        with ProcessPoolExecutor(8) as pool:
            jobs=[pool.submit(one,root,p,path) for path in paths]
            rows=[job.result() for job in jobs]
        cells={}
        for key in np.ndindex(2,2,2):
            g,s,q=key;k=f'{g}-{s}-{q}'
            vals=np.stack([row[key][0] for row in rows])
            hard=np.stack([row[key][1] for row in rows if row[key][1] is not None])
            earlier=base['banks'][str(p)][k]
            np.testing.assert_allclose([vals[:,0].mean(),hard[:,0].mean()],[earlier['accuracy'][0],earlier['hard_accuracy'][0]],atol=1e-6)
            delta=vals[:,0,None]-vals[:,1:];n=len(vals)
            rng=np.random.default_rng([p,g,s,q,629]);idx=rng.integers(n,size=(5000,n))
            ci=np.quantile(delta[idx].mean(1),[.025,.975],axis=0)
            passed=bool((delta.mean(0)>=.05).all() and (ci[0]>0).all())
            if (g,q)==(1,1):ok &= passed
            cells[k]=dict(layouts=n,accuracy=vals.mean(0).tolist(),hard_layouts=len(hard),
                hard=hard.mean(0).tolist(),extra=delta.mean(0).tolist(),ci=ci.tolist(),passed=passed)
        banks[p]=cells
    (root/'amount.json').write_text(json.dumps(dict(spatial_gain=ok,arms=['fixed_pixels','foreground_amount','sorted_within_each_end'],banks=banks),indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('root',type=Path)
    run(parser.parse_args().root)
