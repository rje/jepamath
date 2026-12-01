"""Stage matched ordinary-video grouping lessons from recorded and enlarged footage."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import gzip
import json
from pathlib import Path
import pickle

import numpy as np
import torch
from dense_motion.connector_coat_data import painted_owners
from dense_motion.group_consistency import correct
from dense_motion.native_forecast_groups import rows_for
from dense_motion.native_marker_recovery import readers
from dense_motion.repaint_motion_resolution import measure
from dense_motion.repaint_scale_displacement import owners
from dense_motion.sideways_contact_transfer import coatings, render, settings


@torch.inference_mode()
def collect(root, panel, c, k):
    torch.set_num_threads(1)
    ident = panel*1000000+c*200000+k*1000
    home = root.parent
    dest = root/str(panel)/f'{ident}.pkl.gz'
    if dest.exists() or dest.with_suffix('.rejected').exists():
        return
    sources = [home/name/str(panel)/dest.name for name in ('repaint-weak-grouping','repaint-shared-threshold')]
    for src in sources:
        if not src.exists():
            assert src.with_suffix('.rejected').exists()
            dest.with_suffix('.rejected').write_text('Missing original verified movie')
            return
    n = 3 + (k//4+c)%2
    paint, coats = settings(101+c,k,n,False), coatings(ident,c,k,False)
    heads, cuts = readers(home)
    layout = {}
    ceiling = np.ones((2,2,2),bool)
    hits = np.ones_like(ceiling)
    for a,src in enumerate(sources):
        previous = rows_for(src)
        assert previous is not None
        for q,t in np.ndindex(2,2):
            renderer = partial(render,sign=t,strength=(.48,.96)[a],early_rotation=True)
            film = renderer(ident,c,k,n,paint,coats[q],capture_high=True)
            truth = owners(film)
            if truth is None:
                truth = painted_owners(film,ident,c,k,paint,coats[q],renderer)
            assert (truth>=0).all()
            records = {}
            measure(film,truth,home,cuts if a else (0.,0.),records=records)
            for (s,d,w),row in records.items():
                ref = previous[s,q,t,d,w]
                for key in ('pair','anchor','ov','area','y'):
                    np.testing.assert_array_equal(row[key],ref[key])
                np.testing.assert_array_equal(row['tr'][:,None]==row['tr'],ref['tr'][:,None]==ref['tr'])
                x = row['features']
                np.testing.assert_array_equal(x[0],ref['single_forecast'][0])
                for other in x[1:]:
                    np.testing.assert_array_equal(x[0][:,0],other[:,0])
                    np.testing.assert_array_equal(x[0][:,9:],other[:,9:])
                edge = heads[s](torch.from_numpy(x[2])).numpy() > (cuts[s] if a else 0.)
                hits[a,s,q] &= correct(row,edge)
                y = row['y']
                ceiling[a,s,q] &= correct(row,np.where(np.isfinite(y),y==0,edge))
                layout[a,s,q,t,d,w]=row
    tmp = dest.with_suffix('.tmp')
    with gzip.open(tmp,'wb',compresslevel=2) as f:
        pickle.dump(dict(rows=layout,original=hits,taught=ceiling),f,protocol=5)
    tmp.replace(dest)


def prepare(root):
    for p in (509,511):
        (root/str(p)).mkdir(parents=True,exist_ok=True)
        with ProcessPoolExecutor(10) as pool:
            jobs=[pool.submit(collect,root,p,c,k) for c,k in np.ndindex(4,24)]
            for job in jobs:
                job.result()
    out={'banks':{}}
    gains=[]
    ok=True
    for p in (509,511):
        active=np.zeros(2,int)
        counts=np.zeros((2,2,3),int)
        totals=np.zeros((2,2,2,2),int)
        for f in sorted((root/str(p)).glob('*.pkl.gz')):
            with gzip.open(f,'rb') as stream:
                z=pickle.load(stream)
            totals+=np.stack([z['original'],z['taught']],axis=-1)
            for s in (0,1):
                parts=[]
                for a in (0,1):
                    y=np.concatenate([v['y'] for key,v in z['rows'].items() if key[:2]==(a,s)])
                    parts.append([(y==0).sum(),(y==1).sum(),len(y)])
                if all(sum(v[:2])>0 for v in parts):
                    active[s]+=1
                    counts[s]+=parts
        ok &= bool((active>=90).all() and (counts[...,:2]>=1000).all()
                   and (counts[...,:2].sum(-1)/counts[...,2]>=.95).all())
        gains.append(totals[0,:,1,1]-totals[0,:,1,0])
        out['banks'][p]=dict(active=active.tolist(),counts=counts.tolist(),complete=totals.tolist())
    out['qualifies_teaching']=bool(ok and (np.mean(gains,axis=0)>=6).all())
    (root/'quality.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    prepare(parser.parse_args().root)
