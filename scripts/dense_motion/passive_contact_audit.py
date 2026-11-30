"""Replay an ordinary input with false scoring references and a second input with identical motion."""
from pathlib import Path
import argparse,json,tempfile
import numpy as np
from unittest.mock import patch
from dense_motion import passive_contact_data as bank
from dense_motion.two_weak_probes import film


def audit(home,c,rank):
    ident=509000000+c*200000+rank*1000
    filename=f'{ident}.pkl.gz';original=bank.read(home/'contact-passive-509'/filename)
    source=bank.fixed_film
    def wrong_reference(*args,**kwargs):
        z=source(*args,**kwargs)
        # Synthetic reference pixels, disjoint from the scene. All RGB and ordinary inputs remain original.
        for name in ['cap_masks','track_masks']:
            ms=z[name].copy();ms[:]=False
            for i in range(ms.shape[-3]):ms[...,i,i+1,0]=True
            z[name]=ms
        z['departures']=[np.broadcast_to(z['empty'],d.shape).copy() for d in z['departures']]
        z['end_departures']=[np.broadcast_to(z['empty'],d.shape).copy() for d in z['end_departures']]
        return z
    def rigid(ident,c,rank,n,paint,coat,edit=False,*,sign):
        return film(ident,c,rank,n,paint,coat,True,moving=0,sign=sign)
    def bogus_owners(z,ident,c,rank,paint,*args):
        return np.zeros((2,len(z['movies']),len(paint)),int)
    with tempfile.TemporaryDirectory(dir=home) as tmp:
        root=Path(tmp)
        with patch.object(bank,'fixed_film',wrong_reference),patch.object(bank,'painted_owners',bogus_owners):
            bank.collect(root,509,c,rank%2,only_rank=rank)
        fake=bank.read(root/filename)
        count=0;altered=0
        for k,r in original['rows'].items():
            other=fake['rows'][k]
            for key in ('x','pair','start','app'):
                np.testing.assert_array_equal(r[key],other[key])
            for name in ('native','fractional'):
                for a,b in zip(r[name],other[name]):np.testing.assert_array_equal(a,b)
            count+=len(r['x']);altered+=int(not np.array_equal(r['tr'],other['tr']))
        assert altered>0
        (root/filename).unlink()
        with patch.object(bank,'fixed_film',rigid):
            bank.collect(root,509,c,rank%2,only_rank=rank)
        constant=bank.read(root/filename)['rows']
        duplicate=0;different=0
        for (s,q,t,d,w),r in constant.items():
            ref=constant[s,q,t,d,0]
            np.testing.assert_array_equal(r['x'],ref['x'])
            np.testing.assert_array_equal(r['pair'],ref['pair'])
            duplicate+=len(r['x'])
            different+=int(len(set(r['tr']))!=len(set(ref['tr'])))
        assert different>0
    return dict(layout=ident,unchanged_pairs=count,records_with_changed_lift_reference=altered,
        rigid_identical_pair_inputs=duplicate,rigid_records_with_different_counts=different)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args()
    out=[audit(a.root.parent,0,0),audit(a.root.parent,1,0)]
    (a.root/'feature-audit.json').write_text(json.dumps(out,indent=2)+'\n')
