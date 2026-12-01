"""Render matched size-varying deliveries and one common independently jittered outcome bank."""
import argparse
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from ending_calibration_items import Ineligible
from jepagen.limiter import RenderLimiter
from jepagen.sampler import Template,load_yaml
from two_trip_material import render_family
from two_trip_development import render_layout
from two_trip_endings import make_bank
from dense_motion.quantity_two_trip_inputs import histogram,timeline


def cell_job(args, *, quota=None, namespace=None):
    root,config,split,cell=args
    if quota is None:
        quota=32 if split=='train' else 16
    if namespace is None:
        namespace=1809000000 if split=='train' else 1810000000
    output=root/split/f'cell-{cell}';output.mkdir(parents=True,exist_ok=True)
    template=load_yaml(config,Template);side=('left','right')[cell%2];stock=1+cell//2
    spec=template.model_copy(update={'scene':template.scene.model_copy(update={'hopper_sides':(side,)})})
    limit=RenderLimiter(str(root/'.limiter'),60)
    rows=[];excluded=Counter()
    for j in range(30*quota):
        seed=namespace+10000*cell+j
        axis=len(rows)%2
        def observe(worlds,settled,q):return make_bank(seed,worlds,settled,q,limit)
        try:
            z,physics=render_family(seed,stock,spec,limit,axis)
            med,_=render_layout(seed,stock,spec,limit,payload_box=physics['half_extents_xy_m'][1],thin_axis=axis,ending_observer=observe)
        except Ineligible as error:
            excluded[str(error)]+=1;continue
        except ValueError as error:
            if 'near-copy' not in str(error):raise
            excluded[str(error)]+=1;continue
        assert np.array_equal(z['queries'][1],med['queries'])
        box=med['box'].repeat(8,0).repeat(8,1);roi=box&~z['hopper'];air=~(box|z['hopper'])
        initial=np.stack([histogram(q[:,0][:,roi]) for q in z['queries']])
        assert np.all(initial==initial[0,0])
        target=np.stack([histogram(q[:,-4:][:,:,roi]).mean(1)-initial[0,0] for q in z['queries']])
        banks=(histogram(med['alternatives'][:,:,roi]).mean(1)-initial[0,0]).reshape(4,4,64)
        x=np.stack([timeline(q[:,:51],air) for q in z['queries']])
        path=output/f'{seed}.npz';tmp=path.with_suffix('.tmp.npz')
        np.savez_compressed(tmp,**z,alternatives=med['alternatives'],box=med['box'],
                            x=x,initial=initial[0,0],target=target,banks=banks)
        tmp.replace(path)
        rows.append(dict(seed=seed,cell=cell,orientation=axis,file=str(path.relative_to(root)),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),physics=physics))
        if len(rows)==quota:break
    if len(rows)!=quota:raise ValueError((cell,split,len(rows),excluded))
    manifest=dict(rows=rows,excluded=excluded);(output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(split,cell,len(rows),sum(excluded.values()),flush=True)
    return manifest


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('config',type=Path)
    args=p.parse_args();args.root.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(max_workers=8) as pool:
        data=list(pool.map(cell_job,[(args.root,args.config,s,c) for s in ('train','development') for c in range(4)]))
    rows=[r for cell in data for r in cell['rows']]
    assert len(rows)==len({r['seed'] for r in rows})==192
    (args.root/'manifest.json').write_text(json.dumps(rows,indent=2)+'\n')
