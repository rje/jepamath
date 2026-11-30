"""Change independent displacement with the exact same passive validation layouts."""
import argparse,json,hashlib
from pathlib import Path
from functools import partial
import numpy as np
from dense_motion.passive_contact_data import collect,fixed_film,settings,coatings
from dense_motion.two_weak_probes import film
from dense_motion.motion_evidence_held import build_chain
from dense_motion.localized_probes import read


def render(ident,c,rank,n,paint,coat,edit=False,*,sign,strength):
    z=build_chain(ident,c,rank,(.85,1.15)[(rank//2+c)%2],True,n,
        graph=('bend','branch')[(rank+c)%2] if n==4 else None,
        nudge=bool(strength),nudge_scale=strength,turn_scale=(-1,1)[(sign+rank+c)%2],cap_evidence=True,
        track_evidence=True,end_departures=True,paint_override=paint,link_paint=coat,require_cap_visibility=False)
    if strength==0:
        assert (z['movies']==z['movies'][0]).all()
    return z


def check(home):
    paths=[home/f'contact-{name}-510' for name in ('passive','strong','rigid')]
    panels=[np.load(p/'layouts.npz') for p in paths];sets=[dict(zip(v['ids'],range(len(v['ids'])))) for v in panels]
    ids=sorted(sets[0]);assert all(sorted(ix)==ids for ix in sets)
    boot=np.random.default_rng(510).integers(64,size=(10000,64))
    checked=0
    for ident in ids:
        c,rem=divmod(ident-510000000,200000);rank=rem//1000;n=3+(rank//4+c)%2
        paint=settings(c+101,rank,n,True);coats=coatings(ident,c,rank,True)
        paths2=[p/f'{ident}.pkl.gz' for p in paths]
        if not all(p.exists() for p in paths2):continue
        weak,strong,rigid=map(read,paths2)
        for q in (0,1):
            original=fixed_film(ident,c,rank,n,paint,coats[q],sign=0)['movies'][0,0]
            sha=hashlib.sha256(original.tobytes()).hexdigest()
            assert sha==strong['starts'][q]==rigid['starts'][q]
        for k in weak['pixels']:
            for v in (strong,rigid):np.testing.assert_array_equal(weak['pixels'][k],v['pixels'][k])
        for (s,q,t,d,w),r in rigid['rows'].items():
            np.testing.assert_array_equal(r['x'],rigid['rows'][s,q,t,d,0]['x'])
        checked+=1
    stats={}
    for s,q in np.ndindex(2,2):
        for arm in ('contact','lift','shuffled','native','fractional','appearance'):
            k=f'{s}_{q}_{arm}';a,b,c=[v[k][[ix[i] for i in ids],0] for ix,v in zip(sets,panels)]
            d=b-a
            stats[k]=dict(weak=int(a.sum()),full=int(b.sum()),rigid=int(c.sum()),fixed=int(((b>0)&(a==0)).sum()),
                          lost=int(((a>0)&(b==0)).sum()),gain=[d.mean(),*np.quantile(d[boot].mean(1),[.025,.975])])
    (paths[1]/'matched.json').write_text(json.dumps(dict(common_rendered=checked,systems=stats),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--cell',type=int);p.add_argument('--fold',type=int)
    p.add_argument('--strength',type=float,choices=(0.,1.));a=p.parse_args()
    if a.cell is None:check(a.root)
    else:
        a.root.mkdir(exist_ok=True)
        collect(a.root,510,a.cell,a.fold,renderer=partial(render,strength=a.strength))
