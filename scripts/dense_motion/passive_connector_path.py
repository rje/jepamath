"""Exchange only appearance patches between synchronized connector repaints on native tracks."""
import argparse,gzip,json,pickle
from pathlib import Path
import numpy as np
import torch
from dense_motion.passive_contact_data import fixed_film,associate
from dense_motion.two_weak_probes import settings,coatings,networks
from dense_motion.motion_evidence_held import window,locations,changed_masks,pairs_from_masks
from dense_motion.direct_connection_held import raw_track,patches
from dense_motion.gap_variation_data import patch_features
from dense_motion.localized_probes import read


@torch.inference_mode()
def collect(root,geom,c,fold):
    home=root.parent;source=home/('contact-passive-510' if geom else 'contact-paint-10-510')
    nets=networks(home);root.mkdir(exist_ok=True)
    for rank in range(fold,16,2):
        ident=510000000+c*200000+rank*1000;name=f'{ident}.pkl.gz';dest=root/name
        if dest.exists():continue
        bank=read(source/name);n=3+(rank//4+c)%2;paint=settings(c+101,rank,n,True)
        colors=coatings(ident,c,rank,bool(geom));other=coatings(ident,c,rank,not geom)
        for q in (0,1):
            by={}
            for t in (0,1):
                z=fixed_film(ident,c,rank,n,paint,colors[q],sign=t)
                alt=z if colors[q]==other[q] else fixed_film(ident,c,rank,n,paint,other[q],sign=t)
                np.testing.assert_array_equal(z['empty'],alt['empty'])
                flat=z['movies'].reshape(-1,128,128,3);keep=window(z)
                for s,(mark,cut,app) in enumerate(nets):
                    heat=mark(torch.from_numpy(flat))[:,0].sigmoid().numpy()
                    masks=[changed_masks(im,z['empty'],keep,locations(h,keep,'centroid',cut)) for im,h in zip(flat,heat)]
                    for d in (0,1):
                        order=np.arange(len(flat)).reshape(-1,5)[:,::(-1 if d else 1)]
                        view=z if not d else dict(z,movies=z['movies'][:,::-1].copy(),departures=z['end_departures'])
                        rgb=dict(movies=alt['movies'][:,::-1].copy() if d else alt['movies'],empty=alt['empty'])
                        seq=[masks[i] for i in order.ravel()]
                        for w,(_,pairs,x,_,_,_,ms) in enumerate(pairs_from_masks(view,seq,return_masks=True)):
                            pair=np.asarray(pairs,int).reshape(-1,2);x=np.asarray(x,np.float32).reshape(-1,9,4,3)
                            prev=bank['rows'][s,q,t,d,w]
                            np.testing.assert_array_equal(pair,prev['pair'])
                            pos=np.array([np.argwhere(m).mean(0) for m in ms]).reshape(-1,2)
                            initial=patches(pos,pairs,rgb['movies'][w,0],rgb['empty'])
                            raw,av=raw_track(rgb,w,pairs,x,initial,ms)
                            enc,_=patch_features(app,raw,av,x)
                            tau=4 if d else 0
                            start=32*x[:,tau,:2,:2]+pos[pair].mean(1)[:,None,:]
                            common=(x[:,tau,:2,2]>0).all(1)
                            by[s,t,d,w]=dict(pair=pair,pos=start,ok=common[:,None],enc=enc[:,:96].astype(np.float32))
            unchanged=colors[q]==other[q]
            for (s,t,d,w),v in by.items():
                other_view=by[s,1-t,0,w];hit=associate(v,other_view);i,j=np.where(hit)
                enc=v['enc'];twin=enc.copy();twin[i]=other_view['enc'][j]
                r=bank['rows'][s,q,t,d,w];features=r['x'].copy()
                np.testing.assert_array_equal(hit.any(1),features[:,-1].astype(bool))
                features[:,:96]=(enc+twin)*.5;features[:,113:209]=abs(enc-twin)
                if unchanged:np.testing.assert_array_equal(features,r['x'])
                r['x']=features
        tmp=dest.with_suffix('.tmp')
        with gzip.open(tmp,'wb',compresslevel=1) as f:pickle.dump(bank,f,protocol=5)
        tmp.replace(dest);print(c,rank,ident,flush=True)


def score_paths(home):
    paths={'11':home/'contact-passive-510','00':home/'contact-paint-10-510',
           '10':home/'contact-path-10-510','01':home/'contact-path-01-510'}
    zz={k:np.load(p/'layouts.npz') for k,p in paths.items()}
    ids=zz['11']['ids'];boot=np.random.default_rng(510).integers(64,size=(10000,64))
    def iv(d):return [d.mean(),*np.quantile(d[boot].mean(1),[.025,.975])]
    results={}
    for s,q in np.ndindex(2,2):
        k=f'{s}_{q}_contact';r,app,geometry,both=[zz[n][k][:,0] for n in ('11','10','01','00')]
        for name,z in zz.items():
            np.testing.assert_array_equal(ids,z['ids'])
            source=zz['11' if name[0]=='1' else '00']
            for arm in ('native','fractional','appearance','observed_lift'):
                key=f'{s}_{q}_{arm}';np.testing.assert_array_equal(z[key],source[key])
            if not q:np.testing.assert_array_equal(z[k],zz['11'][k])
        a=(app-r+both-geometry)/2;g=(geometry-r+both-app)/2
        np.testing.assert_array_equal(a+g,both-r)
        results[f'{s}_{q}']=dict(complete=[int(v.sum()) for v in [r,app,geometry,both]],
            appearance=iv(a),geometry=iv(g),total=iv(both-r))
    (paths['10']/'paths.json').write_text(json.dumps(dict(order=['reserved','appearance_familiar','geometry_familiar','familiar'],results=results),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--geometry',type=int,choices=(0,1));p.add_argument('--cell',type=int);p.add_argument('--fold',type=int)
    a=p.parse_args()
    if a.cell is None:score_paths(a.root)
    else:collect(a.root,a.geometry,a.cell,a.fold)
