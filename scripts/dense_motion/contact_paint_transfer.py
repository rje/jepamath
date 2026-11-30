"""Isolate ordinary cap and connector pigment transfer on the same held geometries."""
import argparse,json
from pathlib import Path
import numpy as np
from dense_motion.passive_contact_data import collect,coatings


def summarize(home):
    paths={(i,j):home/('contact-passive-510' if i==j==1 else f'contact-paint-{i}{j}-510') for i,j in np.ndindex(2,2)}
    arrays={k:np.load(p/'layouts.npz') for k,p in paths.items()}
    ids=np.sort(arrays[1,1]['ids']);assert len(ids)==64
    ordered={}
    for k,arr in arrays.items():
        order=np.argsort(arr['ids']);np.testing.assert_array_equal(ids,arr['ids'][order]);ordered[k]={n:arr[n][order] for n in arr}
    changed=[]
    for i in ids:
        c,rem=divmod(i-510000000,200000);rank=rem//1000
        changed.append(coatings(int(i),int(c),int(rank),True)[1]!=coatings(int(i),int(c),int(rank),False)[1])
    changed=np.asarray(changed);assert changed.shape==(64,)
    boot=np.random.default_rng(510).integers(64,size=(10000,64))
    def iv(v):return [float(v.mean()),*np.quantile(v[boot].mean(1),[.025,.975])]
    result={};gates={}
    for s,q in np.ndindex(2,2):
        for arm in ('contact','lift','native','fractional','observed_lift'):
            k=f'{s}_{q}_{arm}';values={setting:v[k][:,0] for setting,v in ordered.items()}
            rr,fr,rf,ff=[values[z] for z in [(1,1),(0,1),(1,0),(0,0)]]
            for cap in (0,1):
                a,b=(values[cap,coat] for coat in (0,1))
                np.testing.assert_array_equal(a[~changed] if q else a,b[~changed] if q else b)
            cap=((ff-rf)+(fr-rr))/2;coat=((ff-fr)+(rf-rr))/2
            np.testing.assert_array_equal(cap+coat,ff-rr)
            result[k]=dict(complete={f'{i}{j}':int(x.sum()) for (i,j),x in values.items()},
                           familiar_gain=iv(ff-rr),cap=iv(cap),coat=iv(coat))
        if q:
            diff=result[f'{s}_1_contact']['familiar_gain'];gates[s]=bool(diff[0]>=6/64 and diff[1]>0)
    (home/'contact-paint-00-510/contrast.json').write_text(json.dumps(dict(changed_prominent=int(changed.sum()),results=result,gates=gates),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--cell',type=int);p.add_argument('--fold',type=int)
    p.add_argument('--cap',type=int,choices=(0,1));p.add_argument('--coat',type=int,choices=(0,1));a=p.parse_args()
    if a.cell is None:summarize(a.root)
    else:
        a.root.mkdir(exist_ok=True)
        collect(a.root,510,a.cell,a.fold,cap_reserved=bool(a.cap),coat_reserved=bool(a.coat))
