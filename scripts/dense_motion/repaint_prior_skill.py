"""Measure backward transfer from folded grouping to previously measured simpler objects."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch
from dense_motion.group_consistency import correct
from dense_motion.motion_evidence_held import window
from dense_motion.native_forecast_groups import pair_features
from dense_motion.native_marker_recovery import geometry,readers
from dense_motion.native_strong_separation import paired_rows
from dense_motion.repaint_extra_links import forest
from dense_motion.repaint_folded_predict import regions,endpoint_features,final_to_initial,predict_tracked
from dense_motion.repaint_folded_transfer import trained
from dense_motion.repaint_forecast_pixels import encoded
from dense_motion.repaint_pixel_fit import ARMS,fitted,predictions
from dense_motion.repaint_split_ranking import weighted_points
from dense_motion.sideways_contact_transfer import coatings,render,settings
from dense_motion.two_weak_probes import components


@torch.inference_mode()
def one(root,c,k):
    torch.set_num_threads(1);home=root.parent
    ident=572000000+c*200000+k*1000;dest=root/f'{ident}.npz'
    if dest.exists():return
    archived=paired_rows(home,572,ident)
    with np.load(home/'native-repaint-student/572-layouts.npz') as earlier:
        valid=bool(earlier['valid'][c*16+k]);reference=earlier['flags'][c*16+k,:,:,:,1,0]
    assert valid and archived is not None
    n=3+(k//4+c)%2;worlds=2**(n-1)
    flags=np.ones((2,2,2,6),bool);queries=np.zeros((*flags.shape,3),int)
    unit=np.zeros((*flags.shape,4),int)
    movement,thresholds=readers(home)
    for a,q,t in np.ndindex(2,2,2):
        film=render(ident,c,k,n,settings(101+c,k,n,True),coatings(ident,c,k,True)[q],
                    sign=t,early_rotation=True,strength=(.48,.96)[a])
        assert (film['movies'][:,0]==film['movies'][0,0]).all()
        for s in (0,1):
            numbers=np.zeros((worlds,6,2),int);exact=np.zeros_like(numbers,bool)
            material=trained(home/'repaint-folded-teaching',(612,614),s,'material')
            for w,clip in enumerate(film['movies']):
                masks,difference=regions(home,clip,film['empty'],window(film),s)
                pos,weighted=zip(*(weighted_points(m,delta) for m,delta in zip(masks,difference,strict=True)))
                feature=endpoint_features(pos,weighted,difference)
                tracks=final_to_initial(pos)
                for end,frame in enumerate((0,4)):
                    r=geometry(masks[frame],pos[frame],film['track_masks'][w,frame],archived[a][s,q,t,end,w]['tr'])
                    row=feature[end];pair=row['pair'];np.testing.assert_array_equal(pair,r['pair'])
                    ordinary=movement[s](torch.from_numpy(row['x'])).numpy()
                    unweighted=movement[s](torch.from_numpy(pair_features(pos,end,pair)[0])).numpy()
                    source=unweighted>(thresholds[s] if a else 0.)
                    prior=np.mean([net(torch.from_numpy(row['prior_x'])).numpy() for net in material],axis=0)
                    structure=forest(r['n'],pair,np.argsort(-prior,kind='stable'))
                    picks=[pair[source],pair[structure&(ordinary>0)]]
                    if not end:
                        raw,visible=encoded(clip,film['empty'],pos,pair)
                        for arm in ARMS:
                            values=np.mean([predictions(fitted(home/'repaint-forecast-pixels',p,s,arm),
                                raw,ordinary,visible) for p in (612,614)],axis=0)
                            picks.append(pair[structure&(values>0)])
                        initial=[components(r['n'],edges)[1] for edges in picks]
                    elif tracks is None:
                        picks.extend([picks[1]]*len(ARMS))
                    else:
                        all_pairs=np.transpose(np.triu_indices(r['n'],1))
                        picks=picks[:1]
                        for first in initial[1:]:
                            group=first[tracks]
                            picks.append(all_pairs[group[all_pairs[:,0]]==group[all_pairs[:,1]]])
                    for j,edges in enumerate(picks):
                        count,grp=components(r['n'],edges)
                        ok=correct(dict(r,pair=edges),np.ones(len(edges),bool))
                        actual=len(set(r['tr']))
                        flags[a,s,q,j]&=ok
                        queries[a,s,q,j]+=[ok,count==actual,1]
                        numbers[w,j,end]=count;exact[w,j,end]=ok
                        if c==0 and k in (0,4) and a==q==t==s==w==0 and j==4:
                            public=predict_tracked(home,clip,film['empty'],window(film),s,(612,614),pixel_arm='movie')[end]
                            other=np.array(public['region_groups'])
                            assert count==public['count'] and np.array_equal(grp[:,None]==grp,other[:,None]==other)
            truth=[archived[a][s,q,t,0,w]['tr'] for w in range(worlds)]
            # Filmed membership equivalence identifies a refinement by one object for
            # a branch or chain without assuming the order of adjacent physical links.
            labels=[v[:,None]==v for v in truth]
            for left in range(worlds):
                for right in range(worlds):
                    n0,n1=len(set(truth[left])),len(set(truth[right]))
                    if n1!=n0+1 or (labels[right]&~labels[left]).any():continue
                    x,y=numbers[left],numbers[right]
                    unit[a,s,q,:,0]+=(y-x==1).sum(1)
                    unit[a,s,q,:,1]+=((x==n0)&(y==n1)).sum(1)
                    unit[a,s,q,:,2]+=(exact[left]&exact[right]).sum(1)
                    unit[a,s,q,:,3]+=2
    np.testing.assert_array_equal(flags[...,0],reference)
    expected=4*(n-1)*2**(n-2)
    assert (unit[...,3]==expected).all()
    tmp=dest.with_suffix('.tmp.npz');np.savez_compressed(tmp,flags=flags,queries=queries,unit=unit,caps=n);tmp.replace(dest)


def run(root):
    root.mkdir(exist_ok=True)
    with ProcessPoolExecutor(5) as pool:
        jobs=[pool.submit(one,root,c,k) for c,k in np.ndindex(4,16)]
        for job in jobs:job.result()
    groups={k:[] for k in ('flags','queries','unit','caps')}
    for path in sorted(root.glob('572*.npz')):
        with np.load(path) as z:
            for k in groups:groups[k].append(z[k])
    f,q,u,caps=(np.stack(v) for v in groups.values());assert len(f)==64
    summary={}
    for tag,keep in [('all',np.ones(64,bool)),('three',caps==3),('four',caps==4)]:
        summary[tag]=dict(layouts=int(keep.sum()),complete=f[keep].sum(0).tolist(),queries=q[keep].sum(0).tolist(),
                          units=u[keep].sum(0).tolist())
    count=f.sum(0)
    passed=bool((count[...,4,None]-count[...,[0,1]]>=-2).all())
    (root/'audit.json').write_text(json.dumps(dict(retained=passed,groups=summary,
         arms=['historical_aligned','tracked_native',*ARMS]),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);run(p.parse_args().root)
