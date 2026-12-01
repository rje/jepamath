"""Hold ordinary tray films fixed while changing the direction of released motion."""
import argparse,json
from pathlib import Path
import numpy as np
from dense_motion.passive_contact_data import collect,fixed_film,settings,coatings
from dense_motion.passive_contact_score import load_reader,evaluate
from dense_motion.motion_evidence_held import build_chain
from dense_motion.localized_probes import read


def render(ident,c,rank,n,paint,coat,edit=False,*,sign,oblique_angle=0.,strength=.48,early_rotation=False,more_poses=False,geometry_scale=None,capture_high=False,chain_arrangement=None,fold_clearance=False,individual_link_evidence=False,record_positions=False,reverse_last_release=False,release_bend=None,isolated_cap_masks=False):
    scale=(.85,1.15)[(rank//2+c)%2] if geometry_scale is None else geometry_scale
    if not np.isfinite(scale) or scale<=0:raise ValueError("geometry scale must be positive and finite")
    return build_chain(ident,c,rank,scale,True,n,
        graph='bend' if chain_arrangement is not None else (('bend','branch')[(rank+c)%2] if n==4 else None),nudge=True,nudge_scale=strength,
        turn_scale=(-1,1)[(sign+rank+c)%2],cap_evidence=True,track_evidence=True,
        end_departures=True,paint_override=paint,link_paint=coat,require_cap_visibility=False,
        lateral_nudge=0 if oblique_angle else (-1,1)[(rank+c)%2],oblique_angle=oblique_angle,early_rotation=early_rotation,more_poses=more_poses,capture_high=capture_high,chain_arrangement=chain_arrangement,fold_clearance=fold_clearance,individual_link_evidence=individual_link_evidence,record_positions=record_positions,reverse_last_release=reverse_last_release,release_bend=release_bend,isolated_cap_masks=isolated_cap_masks)


def validate(root,c):
    base=root.parent/'contact-passive-515';metrics=[]
    for rank in range(16):
        ident=515000000+c*200000+rank*1000;n=3+(rank//4+c)%2
        file=f'{ident}.pkl.gz'
        if not (root/file).exists() or not (base/file).exists():
            for path in (root,base):assert (path/file).exists() or (path/f'{ident}.rejected').exists()
            continue
        a,b=read(base/file),read(root/file)
        assert a['starts']==b['starts'] and a['rows'].keys()==b['rows'].keys()
        for key,row in a['rows'].items():
            other=b['rows'][key]['tr']
            if min(row['tr'].min(),other.min())>=0:np.testing.assert_array_equal(row['tr'],other)
        paint=settings(c+101,rank,n,True)
        for q,coat in enumerate(coatings(ident,c,rank,True)):
            left=[];right=[]
            for t in (0,1):
                la=fixed_film(ident,c,rank,n,paint,coat,sign=t)['movies']
                rb=render(ident,c,rank,n,paint,coat,sign=t)['movies']
                np.testing.assert_array_equal(la[:,:3],rb[:,:3])
                np.testing.assert_array_equal(la[0],rb[0])
                left.append(la);right.append(rb)
            metrics.append([ident,q,len(la),*[len({tuple(f[w].tobytes() for f in movies) for w in range(len(la))}) for movies in (left,right)]])
    (root/f'validation-{c}.json').write_text(json.dumps(metrics)+'\n')


def assess(root):
    models={}
    cut=json.loads((root.parent/'passive-join-threshold/thresholds.json').read_text())['logits']
    for s in (0,1):
        net=load_reader(root.parent/'passive-scale-513/results'/f'{s}-288-8000.pt')
        models[s,'original']=net
        models[s,'calibrated']=lambda x,net=net,cut=cut[s]:net(x)-cut
    systems={};raw={};identifiers={}
    for a,path in [('radial',root.parent/'contact-passive-515'),('lateral',root)]:
        dest=root/a;dest.mkdir(exist_ok=True)
        scores,data,known,failed,iv=evaluate(path,models,['original','calibrated'],515,dest)
        systems[a]=dict(verified=sum(known),failures=[p.stem for p in failed],results=scores)
        with np.load(dest/'layouts.npz') as z:ids=z['ids']
        order=np.argsort(ids);identifiers[a]=ids[order]
        raw[a]={k:np.array(v)[order,0] for k,v in data.items()}
    np.testing.assert_array_equal(*identifiers.values())
    comp={k:iv(raw['lateral'][k]-value) for k,value in raw['radial'].items()}
    checks=np.array(sum((json.loads((root/f'validation-{c}.json').read_text()) for c in range(4)),[])).reshape(-1,5)
    (root/'final.json').write_text(json.dumps(dict(systems=systems,difference=comp,paired_rendered_layouts=len(checks)//2,
        rgb_distinguishability={str(q):checks[checks[:,1]==q,2:].sum(0).tolist() for q in (0,1)}),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--cell',type=int);p.add_argument('--fold',type=int);a=p.parse_args();a.root.mkdir(exist_ok=True)
    if a.cell is None:assess(a.root)
    elif a.fold is None:validate(a.root,a.cell)
    else:collect(a.root,515,a.cell,a.fold,renderer=render)
