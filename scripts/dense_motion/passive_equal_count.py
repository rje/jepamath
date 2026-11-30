"""Distinguish physical partitions at fixed count and bound exact area-only shortcuts."""
import argparse,json
from collections import Counter,defaultdict
from pathlib import Path
from math import comb
import numpy as np
import torch
from dense_motion.passive_contact_data import fixed_film,settings,coatings
from dense_motion.localized_probes import read
from dense_motion.passive_contact_score import load_reader
from dense_motion.two_weak_probes import components
from dense_motion.connector_coat_data import label_graph


def identify(values):
    counts={};ambiguous={}
    for name,targets in values.items():
        correct=sum(max(cs.values()) for cs in targets.values())
        conflict=sum(sum(cs.values()) for cs in targets.values() if len(cs)>1)
        counts[name]=correct;ambiguous[name]=conflict
    return counts,ambiguous


@torch.inference_mode()
def collect(root,c):
    source=root.parent/'contact-passive-510';ck=root.parent/'contact-passive-509/results'
    models={(s,a):load_reader(ck/f'{s}-{a}-8000.pt') for s in (0,1) for a in ('contact','shuffled')}
    cuts=json.loads((root.parent/'localized-probes/locked.json').read_text())['native'];data=[]
    for rank in range(16):
        ident=510000000+c*200000+rank*1000;n=3+(rank//4+c)%2
        rows=read(source/f'{ident}.pkl.gz')['rows'];pt=settings(c+101,rank,n,True);colors=coatings(ident,c,rank,True)
        for q in (0,1):
            zs=[fixed_film(ident,c,rank,n,pt,colors[q],sign=t) for t in (0,1)]
            area=[]
            for z in zs:
                np.testing.assert_array_equal(z['movies'][:,0],np.broadcast_to(z['movies'][0,0],z['movies'][:,0].shape))
                # The renderer already checks that all changed pixels lie within the observed tray window.
                area.append((abs(z['movies'].astype(np.int16)-z['empty']).max(-1)>10).sum((-1,-2)))
            scores=defaultdict(list);v=defaultdict(lambda:defaultdict(Counter));partitions=defaultdict(set)
            W=2**(n-1)
            for w in range(W):
                r=rows[0,q,0,0,w];tr=r['tr'];assert (tr>=0).all()
                sig=tuple((tr[:,None]==tr)[np.triu_indices(n,1)].tolist());count=len(set(tr));partitions[count].add(sig)
                signatures={'start':int(area[0][w,0]),'end':tuple(int(a[w,-1]) for a in area),
                            'all':tuple(int(d) for a in area for d in a[w]),'true_count':count}
                for name,signature in signatures.items():
                    for what,answer in [('count',count),('partition',sig)]:v[name+'_'+what][signature][answer]+=1
                if not 1<count<n:continue
                for s,t,d in np.ndindex(2,2,2):
                    r=rows[s,q,t,d,w];np.testing.assert_array_equal(tr,r['tr'])
                    one,ok,two,matched=r['native'];lo,hi=cuts[str(s)]
                    pred={'native':(r['app']<.5)&~np.where(matched,two>hi,ok&(one>lo)),'observed_lift':r['y']==0}
                    for a in ('contact','shuffled'):pred[a]=models[s,a](torch.from_numpy(r['x'])).numpy()>0
                    for name,m in pred.items():
                        right=components(r['n'],r['pair'][m])[0]==count
                        good=right and label_graph(r['n'],r['pair'],m,r['anchor'],r['ov'],r['area'],tr)
                        scores[f'{s}_{count}_{name}'].append([bool(right),bool(good)])
            for k,ss in partitions.items():assert len(ss)==comb(n-1,k-1)
            ceiling,amb=identify(v)
            data.append(dict(ident=ident,n=n,q=q,worlds=W,area_ceilings=ceiling,ambiguous=amb,
                scores={k:np.all(a,axis=0).astype(int).tolist() for k,a in scores.items()}))
    (root/f'{c}.json').write_text(json.dumps(data)+'\n')


def assess(root):
    data=sum((json.loads((root/f'{c}.json').read_text()) for c in range(4)),[]);assert len(data)==128
    report={};limits={}
    for q in (0,1):
        bank=[r for r in data if r['q']==q]
        for n in (3,4):
            sizes=[r for r in bank if r['n']==n]
            for i in range(2,n):
                for s in (0,1):
                    for arm in ('contact','shuffled','native','observed_lift'):
                        k=f'{s}_{i}_{arm}';x=np.array([r['scores'][k] for r in sizes])
                        report[f'{q}_{n}_{k}']=dict(layouts=len(x),counts=int(x[:,0].sum()),partitions=int(x[:,1].sum()))
        for k in bank[0]['area_ceilings']:
            limits[f'{q}_{k}']=dict(worlds=sum(r['worlds'] for r in bank),max_correct=sum(r['area_ceilings'][k] for r in bank),
                                    ambiguous_worlds=sum(r['ambiguous'][k] for r in bank),layouts_with_conflict=sum(r['ambiguous'][k]>0 for r in bank))
    (root/'final.json').write_text(json.dumps(dict(equal_count=report,area_limits=limits),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--cell',type=int);a=p.parse_args()
    a.root.mkdir(exist_ok=True)
    if a.cell is None:assess(a.root)
    else:collect(a.root,a.cell)
