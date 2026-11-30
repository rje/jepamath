"""Lock motion thresholds on witnessed training tracks and score new ordinary movies."""
import argparse,json
from pathlib import Path
import numpy as np
from dense_motion.two_weak_probes import load_movies,calibrate,score
from dense_motion.connector_coat_score import bounds


def lock(root):
    home=root.parent
    movies=load_movies(home/'two-weak-probes-501',501)
    physical=dict(load_movies(home/'rigid-track-tails',501))
    assert len(movies)==len(physical)==32
    original=calibrate(movies);negative={}
    for s in (0,1):
        single=[];paired=[]
        for ident,records in movies:
            for key,v in records.items():
                seed,_,j,_,_,_=key
                if seed!=s:continue
                a=physical[ident][key]
                use=(v['known']&~v['target']&(v['y']==0)) if j else np.ones(len(v['y']),bool)
                single.extend(v['single'][use&v['valid']&a['stable']])
                paired.extend(v['paired'][use&v['match']&a['both_stable']])
        negative[str(s)]=[float(np.quantile(v,.95,method='higher')) for v in (single,paired)]
    previous=json.loads((home/'two-weak-probes-501/thresholds.json').read_text())
    assert original==previous['all_layouts']
    (root/'locked.json').write_text(json.dumps(dict(original=original,witnessed=negative),indent=2)+'\n')


def assess(root):
    movies=load_movies(root,503);assert len(movies)==64
    cuts=json.loads((root/'locked.json').read_text())
    prior=json.loads((root.parent/'cap-surface-flow/thresholds.json').read_text())
    cuts['incumbent']={str(s):[prior[f'{s}_0']['threshold']]*2 for s in (0,1)}
    for arm,v in cuts.items():
        dest=root/arm;dest.mkdir(exist_ok=True);score(dest,503,movies,[v]*4)
    boot=np.random.default_rng(503197).integers(64,size=(10000,64))
    data={a:np.load(root/a/'layouts.npz') for a in cuts}
    reports={a:json.loads((root/a/'final.json').read_text()) for a in cuts}
    np.testing.assert_array_equal(data['original']['ids'],data['witnessed']['ids'])
    effects={};gates={}
    for s in (0,1):
        adequate=[];quality=reports['witnessed']['quality'][s]
        accept=reports['witnessed']['verified']==64 and quality[1]/quality[0]>=.95
        for q in (0,1):
            key=f'{s}_{q}_two';w=data['witnessed'][key][:,0]
            effects[f'{s}_{q}']=bounds(w-data['original'][key][:,0],boot)
            effects[f'{s}_{q}_versus_incumbent_single']=bounds(w-data['incumbent'][f'{s}_{q}_one'][:,0],boot)
            effects[f'{s}_{q}_versus_incumbent_paired']=bounds(w-data['incumbent'][key][:,0],boot)
            adequate.append(w.mean()>=.75)
        delta=effects[f'{s}_1'];gates[s]=dict(reference_quality=bool(accept),paired_benefit=bool(accept and reports['witnessed']['gates'][str(s)]),
                calibration_benefit=bool(accept and ((delta[0]>=.10 and delta[1]>0) if s==0 else delta[0]>=-.05)),adequate=bool(accept and all(adequate)))
    (root/'final.json').write_text(json.dumps(dict(calibration_effects=effects,gates=gates),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--lock',action='store_true');a=p.parse_args()
    if a.lock:lock(a.root)
    else:assess(a.root)
