"""Check physical membership exchanges at fixed cardinality in separate ordinary movies."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import torch

from dense_motion.repaint_extra_links import forest
from dense_motion.repaint_folded_transfer import load_rows,trained
from dense_motion.group_consistency import correct
from dense_motion.two_weak_probes import components


@torch.inference_mode()
def one(root,p,path):
    torch.set_num_threads(1)
    dest=root/'equal-count'/str(p)/path.name
    if dest.exists():return
    dataset=root.parent/'repaint-forecast-pixels'
    src=root.parent/'repaint-folded-teaching'
    rows=load_rows(src/str(p)/(path.stem+'.pkl.gz'))
    with np.load(path) as entry:
        logits=entry['logits']
        reference=entry['queries'][...,0,:2]
    with np.load(dataset/str(p)/path.name) as encoded:
        keys=encoded['keys']
    arms=len(logits);shape=(2,2,2,2)
    table=np.zeros((*shape,arms,5),int)
    conditional=np.zeros((*shape,3),int)
    reproduction=np.zeros((2,2,2,arms,2),int)
    for g,s,q,t in np.ndindex(2,2,2,2):
        net,=trained(src,(1226-p,),s,'material')
        group=[];counts=[];success=[];actual=[];observed=[]
        for w in range(8):
            r=rows[g,0,q,t,s,0,w]
            if w:
                for k in ('anchor','ov','area','pair'):
                    np.testing.assert_array_equal(r[k],rows[g,0,q,t,s,0,0][k])
            ix=(keys[:,:5]==[g,s,q,t,w]).all(1)
            np.testing.assert_array_equal(keys[ix,5:],r['pair'])
            prior=net(torch.from_numpy(r['prior_x'])).numpy()
            permitted=forest(r['n'],r['pair'],np.argsort(-prior,kind='stable'))
            selected=permitted[None,:]&(logits[:,ix]>0)
            physical_count=len(set(r['tr']))
            decisions=[components(r['n'],r['pair'][edges]) for edges in selected]
            number=np.array([n for n,_ in decisions])
            exact=np.array([correct(r,e) for e in selected],bool)
            reproduction[g,s,q,:,0]+=exact
            reproduction[g,s,q,:,1]+=(number==physical_count)
            group.append([v[:,None]==v for _,v in decisions])
            observed.append(selected)
            counts.append(number);success.append(exact);actual.append(physical_count)
        for k,n in enumerate((2,3)):
            worlds=np.flatnonzero(np.array(actual)==n)
            assert len(worlds)==3
            for a,b in combinations(worlds,2):
                ra=rows[g,0,q,t,s,0,int(a)];rb=rows[g,0,q,t,s,0,int(b)]
                assert not np.array_equal(ra['tr'][:,None]==ra['tr'],rb['tr'][:,None]==rb['tr'])
                both=(counts[a]==n)&(counts[b]==n)
                exact=success[a]&success[b]
                reused=success[a]&np.array([correct(rb,e) for e in observed[a]])
                changed=np.array([not np.array_equal(v,w) for v,w in zip(group[a],group[b],strict=True)])
                assert not reused.any() and (changed[exact]).all()
                for j,values in enumerate((both,exact,reused,changed,1)):
                    table[g,s,q,k,:,j]+=values
                if both[0] and both[3]:
                    conditional[g,s,q,k]+=[exact[0],exact[3],1]
    np.testing.assert_array_equal(reproduction,reference)
    out=dest.with_suffix('.tmp.npz')
    np.savez_compressed(out,table=table,conditional=conditional)
    out.replace(dest)


def run(root):
    study=json.loads((root/'training.json').read_text())
    ok=True;banks={}
    for p in (612,614):
        dest=root/'equal-count'/str(p);dest.mkdir(parents=True,exist_ok=True)
        paths=sorted((root/'evaluation'/str(p)).glob('*.npz'))
        with ProcessPoolExecutor(8) as pool:
            jobs=[pool.submit(one,root,p,path) for path in paths]
            for j in jobs:j.result()
        data=[];conditional=[]
        for path in paths:
            with np.load(dest/path.name) as z:
                data.append(z['table']);conditional.append(z['conditional'])
        data=np.stack(data);n=len(data);assert (data[...,4]==6).all()
        rates=data[...,1]/6
        difference=rates[...,3,None]-rates[...,[0,2]]
        prominent=difference[:,1,:,1]
        bootstrap=np.random.default_rng([633,p]).integers(n,size=(5000,n))
        ci=np.quantile(prominent[bootstrap].mean(1),[.025,.975],axis=0)
        passed=bool((prominent.mean(0)>=.05).all() and (ci[0,...,0]>0).all())
        ok &= passed
        banks[p]=dict(layouts=n,tallies=data.sum(0).tolist(),both_systems_correct_counts=np.sum(conditional,axis=0).tolist(),
                      folded_prominent_difference=prominent.mean(0).tolist(),interval=ci.tolist(),passes=passed)
    (root/'equal-count.json').write_text(json.dumps(dict(qualified=ok,banks=banks,arms=study['arms'],counts=[2,3],
        metrics=['both_right_count','both_right_groups','reused_correct_both','partition_changed','comparisons'],
        conditional=['native_exact','movie_exact','both_counts_right_for_both']),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path)
    run(p.parse_args().root)
