"""Test a single-movie rotation forecast on regions found in ordinary RGB video."""
import argparse,hashlib,itertools,json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache,partial
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from dense_motion.connector_coat_data import painted_owners
from dense_motion.initial_scale_confirmation import choose,multiscale
from dense_motion.local_contact import requested_pixels
from dense_motion.localized_probes import read
from dense_motion.motion_evidence_held import changed_masks,locations,window
from dense_motion.passive_contact_data import networks
from dense_motion.rotation_before_release import spin_forecast
from dense_motion.sideways_contact_transfer import render,settings,coatings
from dense_motion.three_cap_assembly import Reject


@lru_cache(maxsize=1)
def setup(home):
    return networks(home),json.loads((home/'observed-size-marker/locked.json').read_text())['threshold']


def observe(film,net,cut,use,expected,pairs):
    movies=film['movies'];frames=movies.reshape(-1,128,128,3);obs=torch.from_numpy(frames)
    heat=multiscale(net,obs) if use else net(obs)[:,0].sigmoid().numpy()
    coords=[]
    keep=window(film)
    for k,(im,hm) in enumerate(zip(frames,heat)):
        marks=locations(hm,keep,'centroid',cut);regions=changed_masks(im,film['empty'],keep,marks)
        if k%5==0:np.testing.assert_array_equal(requested_pixels(regions,marks),expected)
        coords.append(np.array([np.argwhere(mask).mean(0) for mask in regions]).reshape(-1,2))
    scores=np.full((len(movies),len(pairs),2),np.nan)
    for w in range(len(movies)):
        seg=coords[5*w:5*w+5]
        if len(seg[0])<2 or any(len(v)!=len(seg[0]) for v in seg):continue
        tracks=[seg[0]]
        for v in seg[1:]:
            cost=((tracks[-1][:,None]-v[None,:])**2).sum(-1)
            _,perm=linear_sum_assignment(cost);tracks.append(v[perm])
        fc,dist=spin_forecast(np.array(tracks)[None,None],pairs)
        scores[w]=np.stack([fc[0,0],dist[0,0]],-1)
    return scores


def row_scores(y,new,old):
    acc=[]
    for j in range(y.shape[1]):
        joined=np.flatnonzero(y[:,j]==0);split=np.flatnonzero(y[:,j]==1)
        for a,b in itertools.product(joined,split):
            diff=np.array([new[b,j,0]-new[a,j,0],old[b,j,0]-old[a,j,0],new[b,j,1]-new[a,j,1]])
            ok=np.isfinite(diff).all();values=(diff>0)+.5*(diff==0) if ok else np.full(3,.5)
            acc.append([*values,ok])
    a=np.array(acc).reshape(-1,4);n=len(a)
    return dict(count=n,covered=int(a[:,3].sum()),scores=(a[:,:3].mean(0) if n else np.full(3,.5)).tolist(),
                tracked_sum=a[a[:,3]>0,:3].sum(0).tolist())


@torch.inference_mode()
def scene(root,panel,cell,rank):
    home=root.parent;n=3+(rank//4+cell)%2;ident=panel*1000000+cell*200000+rank*1000;reserved=panel==523
    folder={509:'selected-lesson',511:'stopping',523:'order'}[panel]
    path=home/f'{folder}-{panel}-lateral'/f'{ident}.pkl.gz'
    if not path.exists():
        assert path.with_name(f'{ident}.rejected').exists()
        return {}
    bank=read(path);nets,limits=setup(home)
    paint=settings(101+cell,rank,n,reserved)
    result={}
    try:
        for q,coat in enumerate(coatings(ident,cell,rank,reserved)):
            for t in (0,1):
                kwargs=dict(sign=t)
                old=render(ident,cell,rank,n,paint,coat,**kwargs)
                new=render(ident,cell,rank,n,paint,coat,early_rotation=True,**kwargs)
                np.testing.assert_array_equal(old['movies'][:,[0,-1]],new['movies'][:,[0,-1]])
                first=new['movies'][0,0]
                assert hashlib.sha256(first.tobytes()).hexdigest()==bank['starts'][q]
                witness=painted_owners(new,ident,cell,rank,paint,coat,partial(render,early_rotation=True,sign=t))
                if (witness<0).any() or not np.array_equal(witness[0],witness[1]):return {}
                for s,(net,cut,_) in enumerate(nets):
                    use,_=choose(net,cut,torch.from_numpy(first),new['empty'],window(new),s,limits)
                    assert use==bank['scale_choices'][s,q][0]
                    rows=[bank['rows'][s,q,t,0,w] for w in range(len(new['movies']))]
                    for ref,r in zip(witness[0],rows):
                        np.testing.assert_array_equal(r['tr'],ref)
                        np.testing.assert_array_equal(rows[0]['pair'],r['pair'])
                    pair=rows[0]['pair'];pixels=bank['pixels'][s,q]
                    probes=[observe(film,net,cut,use,pixels,pair) for film in (new,old)]
                    labels=np.stack([row['y'] for row in rows])
                    result[f'{s}_{q}_{t}']=row_scores(labels,*probes)
    except Reject:return {}
    return result


def evaluate(root,panel,pool):
    ranks=16 if panel==523 else 8;n=4*ranks
    calls=[pool.submit(scene,root,panel,c,k) for c in range(4) for k in range(ranks)]
    records=[f.result() for f in calls]
    rng=np.random.default_rng(panel);boot=rng.integers(n,size=(10000,n))
    systems={};gate=True
    empty=dict(scores=[.5]*3,count=0,covered=0,tracked_sum=[0]*3)
    for s,q in np.ndindex(2,2):
        both=[[r.get(f'{s}_{q}_{t}',empty) for t in (0,1)] for r in records]
        supported=sum(any(v['count'] for v in pair) for pair in both)
        obs=[z for pair in both for z in pair]
        covered=sum(v['covered'] for v in obs);total=sum(v['count'] for v in obs)
        coverage=covered/total if total else 0.
        v=np.array([[z['scores'] for z in pair] for pair in both]).mean(1)
        diff=v[:,0,None]-v[:,1:];ci=np.quantile(diff[boot].mean(1),[.025,.975],axis=0).T
        avg=v.mean(0);gain=diff.mean(0)
        conditional=(np.sum([x['tracked_sum'] for x in obs],0)/covered).tolist() if covered else None
        systems[f'{s}_{q}']=dict(supported=supported,comparisons=total,tracked=covered,coverage=coverage,full=avg.tolist(),
                                  conditional=conditional,gains=gain.tolist(),intervals=ci.tolist())
        if q:gate &= supported>=(56 if n==64 else 28) and coverage>=.70 and avg[0]>=.70 and gain[0]>=.10 and gain[1]>=.05 and np.all(ci[:,0]>0)
    (root/f'{panel}.json').write_text(json.dumps(dict(layouts=n,physically_verified=sum(bool(v) for v in records),order=['early_forecast','original_forecast','early_distance'],
                                                    systems=systems,qualifies=bool(gate)),indent=2)+'\n')
    return gate


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args()
    with ProcessPoolExecutor(8) as pool:
        passed=[evaluate(a.root,k,pool) for k in (509,511)]
        if all(passed):evaluate(a.root,523,pool)
