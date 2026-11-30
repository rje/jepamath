"""Separate reader errors from groupings the ordinary candidate regions cannot express."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from dense_motion.local_data_scaling import PANELS, paths
from dense_motion.localized_probes import read
from dense_motion.neighbor_context import MOTIONS
from dense_motion.passive_proposal_ceiling import outcome


def inspect(root, panel, m, *, by_view=False):
    n = 64 if panel == 532 else 96
    possible = np.zeros((n, 2, 2), bool)
    counts = {(s,q): Counter() for s,q in np.ndindex(2,2)}
    views = np.zeros((n,2,2,5),bool) if by_view else None
    verified = 0
    for i in range(n):
        cell,rank = divmod(i,n//4)
        ident = panel*1000000 + cell*200000 + rank*1000
        f = paths(root.parent,panel,MOTIONS[m])/f'{ident}.pkl.gz'
        if not f.exists():
            assert f.with_name(f'{ident}.rejected').exists()
            continue
        rows = read(f)['rows']
        if any((r['tr']<0).any() or not np.array_equal(r['tr'],rows[s,1-q,t,d,w]['tr']) for (s,q,t,d,w),r in rows.items()):
            continue
        verified += 1
        possible[i] = True
        if by_view:
            flags = np.zeros((2,2,2,2,len({k[-1] for k in rows})),bool)
        for (s,q,t,d,w),row in rows.items():
            result = outcome(row)
            possible[i,s,q] &= result == 'possible'
            counts[s,q][result] += 1
            if by_view:flags[s,q,t,d,w] = result == 'possible'
        if by_view:
            views[i] = np.stack([flags.all((2,3,4)),flags.any(3).all((2,3)),flags.any((2,3)).all(2),
                                 flags[:,:,:,0].all((2,3)),flags[:,:,:,1].all((2,3))],axis=-1)
    if by_view:return views
    return possible, verified, {f'{s}_{q}':dict(v) for (s,q),v in counts.items()}


def collect(root, panels):
    tasks = [(p,m) for p in panels for m in range(2)]
    with ProcessPoolExecutor(6) as pool:
        futures = {key:pool.submit(inspect,root,*key) for key in tasks}
        for panel in panels:
            results=[futures[panel,m].result() for m in range(2)]
            flags=np.stack([v[0] for v in results],axis=1)
            np.savez_compressed(root/f'{panel}-ceiling.npz',possible=flags)
            data=dict(verified=[v[1] for v in results],order=['movement','reader seed','connector appearance'],
                      movements=MOTIONS,possible=flags.sum(0).tolist(),query_causes=[v[2] for v in results])
            (root/f'{panel}-ceiling.json').write_text(json.dumps(data,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('panel',type=int,nargs='*')
    args=p.parse_args()
    collect(args.root,args.panel or (*PANELS,512))
