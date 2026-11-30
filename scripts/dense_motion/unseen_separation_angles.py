"""Evaluate frozen contact readers on opposite oblique slides in the same fresh arrangements."""
import argparse,json
from pathlib import Path
from functools import partial
import numpy as np
from dense_motion.passive_contact_data import fixed_film,settings,coatings,read
from dense_motion.sideways_contact_transfer import render
from dense_motion.passive_contact_score import evaluate
from dense_motion.passive_proposal_ceiling import outcome
from dense_motion.learn_directional_motion import ARMS,frozen_readers,features

REGIMES=('radial','lateral','plus','minus')
RENDERERS=(fixed_film,render,partial(render,oblique_angle=60.),partial(render,oblique_angle=-60.))


def check(root,c,panel=518):
    home=root.parent;counts={a:[] for a in REGIMES};matched=[]
    for rank in range(16):
        ident=panel*1000000+c*200000+rank*1000;n=3+(rank//4+c)%2;name=f'{ident}.pkl.gz';captured={}
        for a,fn in zip(REGIMES,RENDERERS):
            file=home/f'passive-directions-{panel}-{a}'/name
            if not file.is_file():
                assert file.with_name(str(ident)+'.rejected').is_file()
                counts[a].append([ident,[[False]*2 for _ in range(2)]]);continue
            data=read(file);captured[a]=data;possible=np.ones((2,2),bool)
            for (s,q,t,d,w),r in data['rows'].items():
                if possible[s,q]:possible[s,q]=(r['tr']>=0).all() and outcome(r)=='possible'
            counts[a].append([ident,possible.tolist()])
        if set(captured)!=set(REGIMES):continue
        base=captured['radial'];paint=settings(101+c,rank,n,True)
        for a in REGIMES[1:]:
            b=captured[a];assert base['starts']==b['starts'] and base['rows'].keys()==b['rows'].keys()
            for k,r in base['rows'].items():
                alt=b['rows'][k]['tr']
                if min(r['tr'].min(),alt.min())>=0:np.testing.assert_array_equal(r['tr'],alt)
        for coat in coatings(ident,c,rank,True):
            for t in (0,1):
                f=fixed_film(ident,c,rank,n,paint,coat,sign=t)['movies']
                for fn in RENDERERS[1:]:
                    g=fn(ident,c,rank,n,paint,coat,sign=t)['movies']
                    np.testing.assert_array_equal(f[0],g[0])
                    np.testing.assert_array_equal(f[:,:3],g[:,:3])
        matched.append(ident)
    (root/f'checked-{c}.json').write_text(json.dumps(dict(matched=matched,possible=counts))+'\n')


def evaluate_regimes(root,panel,models,names):
    home=root.parent;systems={};values={}
    checks=[json.loads((root/f'checked-{c}.json').read_text()) for c in range(4)];ids0=None
    for a in REGIMES:
        dest=root/a;dest.mkdir(exist_ok=True)
        r,data,known,failed,iv=evaluate(home/f'passive-directions-{panel}-{a}',models,names,panel,dest,input_features=features)
        with np.load(dest/'layouts.npz') as z:idx=np.argsort(z['ids']);ids=z['ids'][idx]
        if ids0 is None:ids0=ids
        else:np.testing.assert_array_equal(ids0,ids)
        values[a]={k:np.array(v)[idx,0] for k,v in data.items()}
        checked=sorted(sum((ch['possible'][a] for ch in checks),[]));np.testing.assert_array_equal(ids,[i for i,v in checked])
        cap=np.array([v for i,v in checked]);assert cap.shape==(64,2,2)
        for s,q in np.ndindex(2,2):
            for m in names:assert (values[a][f'{s}_{q}_{m}']<=cap[:,s,q]).all()
        systems[a]=dict(verified=sum(known),failures=[p.stem for p in failed],systems=r,possible=cap.sum(0).tolist())
    return systems,values,iv,sum(len(ch['matched']) for ch in checks)


def assess(root):
    lesson=root.parent/'directional-lesson-517'
    models=frozen_readers(lesson,lesson/'results');names=(*ARMS,'calibrated','motion_veto')
    systems,values,iv,matched=evaluate_regimes(root,518,models,names)
    comparisons={};eligible=all(r['verified']>=.95*64 for r in systems.values())
    for s,q in np.ndindex(2,2):
        k=f'{s}_{q}_';p=k+'mixed_vector';base=k+'calibrated'
        sign=[values[a][p]-values[a][base] for a in ('plus','minus')]
        oblique=(values['plus'][p]+values['minus'][p])/2
        trained=(values['radial'][p]+values['lateral'][p])/2
        both=iv((sign[0]+sign[1])/2)
        comparisons[k]=dict(plus_gain=iv(sign[0]),minus_gain=iv(sign[1]),average_gain=both,novel_minus_practiced=iv(oblique-trained),
                            transfer=bool(eligible and both[0]>=6/64 and both[1]>0 and min(d.mean() for d in sign)>=0))
    absolute={m:bool(eligible and min(systems[a]['systems'][f'{s}_{q}_{m}']['complete'][0] for a in REGIMES for s,q in np.ndindex(2,2))>=.75) for m in names}
    (root/'final.json').write_text(json.dumps(dict(results=systems,matched=matched,comparisons=comparisons,absolute=absolute),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--cell',type=int);a=p.parse_args()
    if a.cell is None:assess(a.root)
    else:check(a.root,a.cell)
