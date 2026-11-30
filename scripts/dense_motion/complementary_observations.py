"""Pool evidence for the same visible pair under two physically distinct movements."""
import argparse,json
from pathlib import Path

import numpy as np
import torch

from dense_motion.group_consistency import correct
from dense_motion.learn_directional_motion import features
from dense_motion.localized_probes import read
from dense_motion.passive_contact_score import load_reader


def unique_edges(start):
    result={}
    for i,pair in enumerate(start):
        a,b=sorted(pair)
        if a>=0 and a!=b:
            result[a,b]=i if (a,b) not in result else None
    return {k:v for k,v in result.items() if v is not None}


def pooled(row,other):
    scores,ids=row
    companion,match=other
    result=scores.copy()
    keys=ids.keys() & match.keys()
    for pair in keys:
        i=ids[pair];j=match[pair]
        result[i]=(float(scores[i])+float(companion[j]))*.5
    return result,len(keys)


@torch.inference_mode()
def assess(dest,panel):
    home=dest.parent
    names=('radial','lateral')
    archive=home/('unseen-angle-518' if panel==518 else 'directional-scale-519')
    head='mixed_vector' if panel==518 else 'archive'
    nets=[load_reader(home/'directional-lesson-517/results'/f'{s}-mixed_vector-8000.pt') for s in (0,1)]
    data={}
    coverage={}
    with np.load(archive/'radial/layouts.npz') as za,np.load(archive/'lateral/layouts.npz') as zb:
        assert len(set(za['ids']))==len(set(zb['ids']))==64 and set(za['ids'])==set(zb['ids'])
        for ident in sorted(za['ids']):
            banks=[read(home/f'passive-directions-{panel}-{m}'/f'{ident}.pkl.gz') for m in names]
            a,b=banks
            assert a['starts']==b['starts'] and a['rows'].keys()==b['rows'].keys()
            for k,v in a['pixels'].items():np.testing.assert_array_equal(v,b['pixels'][k])
            index=[{k:(nets[k[0]](torch.from_numpy(features(r))).numpy(),unique_edges(r['start'])) for k,r in v['rows'].items()} for v in banks]
            worlds=sorted({k[-1] for k in a['rows']})
            assert worlds==list(range(len(worlds))) and len(worlds)>1
            flags={}
            for k,ra in a['rows'].items():
                s,q,t,d,w=k
                assert (ra['tr']>=0).all()
                for rows in (a['rows'],b['rows']):
                    for qq in (q,1-q):np.testing.assert_array_equal(ra['tr'],rows[s,qq,t,d,w]['tr'])
                other_world=(*k[:-1],(w+1)%len(worlds))
                for j,m in enumerate(names):
                    r=banks[j]['rows'][k];base=index[j][k]
                    scores,n=pooled(base,index[1-j][k])
                    wrong,_=pooled(base,index[1-j][other_world])
                    np.testing.assert_array_equal(pooled(base,base)[0],base[0])
                    name=f'{s}_{q}_{m}'
                    counts=coverage.setdefault(name,np.zeros(2,int))
                    counts+=[n,len(base[0])]
                    good=np.array([correct(r,logits>0) for logits in (base[0],scores,wrong)])
                    flags[name]=flags.get(name,np.ones(3,bool)) & good
            for s,q in np.ndindex(2,2):
                for j,m in enumerate(names):
                    z=(za,zb)[j]
                    i=np.where(z['ids']==ident)[0].item()
                    assert flags[f'{s}_{q}_{m}'][0]==z[f'{s}_{q}_{head}'][i,0]
                flags[f'{s}_{q}_both']=flags[f'{s}_{q}_radial'] & flags[f'{s}_{q}_lateral']
            for k,v in flags.items():data.setdefault(k,[]).append(v)
    rng=np.random.default_rng(panel)
    samples=rng.integers(64,size=(10000,64))
    stats={}
    for k,values in data.items():
        v=np.asarray(values,dtype=int)
        diff=v[:,1]-v[:,0]
        stats[k]=dict(counts=v.sum(0).tolist(),matched_minus_base=[int(diff.sum()),*np.quantile(diff[samples].sum(1),[.025,.975]).tolist()])
        if k in coverage:stats[k]['matched_edges_and_total']=coverage[k].tolist()
    gate=True
    for s in (0,1):
        lat=stats[f'{s}_1_lateral'];ra=stats[f'{s}_1_radial'];gain,lo,_=lat['matched_minus_base']
        gate &= gain>=6 and lo>0 and lat['counts'][1]>lat['counts'][2] and ra['matched_minus_base'][0]>=-3
    absolute=all(v['counts'][1]>=48 for v in stats.values())
    return dict(panel=panel,layouts=64,stats=stats,qualifies=bool(gate),absolute=bool(absolute))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('panel',type=int,choices=(518,519))
    args=parser.parse_args()
    out=assess(args.root,args.panel)
    (args.root/f'{args.panel}.json').write_text(json.dumps(out,indent=2)+'\n')
