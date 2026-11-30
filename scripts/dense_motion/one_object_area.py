"""Evaluate matched object-count contrasts against their actual foreground-area trajectories."""
import argparse,hashlib,json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from dense_motion.group_consistency import correct
from dense_motion.learn_directional_motion import features
from dense_motion.localized_probes import read
from dense_motion.one_object_difference import refinements
from dense_motion.passive_contact_score import load_reader
from dense_motion.sideways_contact_transfer import coatings,render,settings
from dense_motion.two_weak_probes import components


def relation(delta):
    if not delta.any():return 'identical'
    if delta.max()<=0:return 'never_more'
    if delta.min()>=0:return 'never_less'
    return 'mixed'


@torch.inference_mode()
def collect(root,panel,cell):
    home=root.parent
    folder=home/f'{"removal" if panel==522 else "order"}-{panel}-lateral'
    heads=[load_reader(home/'additional-removal-lessons/results'/f'{s}-extra-8000.pt') for s in (0,1)]
    layouts=[]
    for rank in range(16):
        ident=panel*1000000+cell*200000+rank*1000
        bank=read(folder/f'{ident}.pkl.gz');rows=bank['rows']
        worlds=sorted({k[-1] for k in rows});n=len(rows[0,0,0,0,0]['tr']);stats={}
        for q,coat in enumerate(coatings(ident,cell,rank,True)):
            area=[]
            for t in (0,1):
                film=render(ident,cell,rank,n,settings(101+cell,rank,n,True),coat,sign=t)
                movies=film['movies']
                assert hashlib.sha256(movies[0,0].tobytes()).hexdigest()==bank['starts'][q]
                np.testing.assert_array_equal(movies[:,0],np.broadcast_to(movies[0,0],movies[:,0].shape))
                foreground=(abs(movies.astype(np.int16)-film['empty']).max(-1)>10)
                area.append(foreground.sum((-1,-2)))
            area=np.array(area)
            truth=np.stack([rows[0,q,0,0,w]['tr'] for w in worlds])
            pairs=refinements(truth);counts=np.array([len(set(v)) for v in truth]);groups=defaultdict(list)
            for i,j in pairs:
                dx=area[:,j]-area[:,i]
                groups[relation(dx)].append((i,j));groups['all'].append((i,j))
                if not dx[:,-1].any():groups['terminal_tie'].append((i,j))
            for s in (0,1):
                values=defaultdict(list)
                for t,d in np.ndindex(2,2):
                    pred=[];membership=[]
                    for w,tr in zip(worlds,truth):
                        r=rows[s,q,t,d,w];np.testing.assert_array_equal(r['tr'],tr)
                        edges=heads[s](torch.from_numpy(features(r))).numpy()>0
                        pred.append(components(r['n'],r['pair'][edges])[0]);membership.append(correct(r,edges))
                    pred=np.array(pred);member=np.array(membership)
                    chance=(pred[None,:]-pred[:,None]==1).sum()/(len(pred)*(len(pred)-1))
                    for name,selected in groups.items():
                        a,b=np.array(selected).T
                        values[name].append(np.array([(pred[b]-pred[a]==1).mean(),((pred[a]==counts[a])&(pred[b]==counts[b])).mean(),
                                                     (member[a]&member[b]).mean(),chance]))
                for name,vec in values.items():
                    stats[f'{s}_{q}_{name}']=[len(groups[name]),*np.mean(vec,axis=0).tolist()]
        layouts.append([ident,stats])
    (root/f'{panel}-{cell}.json').write_text(json.dumps(layouts)+'\n')


def assess(root,panel):
    layouts=sum((json.loads((root/f'{panel}-{c}.json').read_text()) for c in range(4)),[])
    assert len({k for k,v in layouts})==64
    earlier=json.loads((root.parent/'one-object-difference'/f'{panel}.json').read_text())['results']
    out={}
    for s,q in np.ndindex(2,2):
        total=0
        for name in ('identical','never_more','never_less','mixed','terminal_tie','all'):
            key=f'{s}_{q}_{name}'
            rows=np.array([v[key] for _,v in layouts if key in v]);n=len(rows)
            info=dict(layouts=n,physical_contrasts=0 if not n else int(rows[:,0].sum()))
            if n:
                v=rows[:,1:];info['means']=v.mean(0).tolist()
                if n>=10:
                    boot=np.random.default_rng(panel).integers(n,size=(10000,n))
                    info['change_ci']=np.quantile(v[boot,0].mean(1),[.025,.975]).tolist()
                if name=='all':
                    np.testing.assert_allclose(v.mean(0),earlier[f'lateral_{s}_{q}_0']['means'],atol=1e-12)
                    assert info['physical_contrasts']==total
            if name not in ('all','terminal_tie'):total+=info['physical_contrasts']
            out[key]=info
    (root/f'{panel}.json').write_text(json.dumps(dict(panel=panel,order=['change_by_one','both_counts','both_memberships','shuffled_change_by_one'],results=out),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('panel',type=int,choices=(522,523));p.add_argument('--cell',type=int);a=p.parse_args()
    if a.cell is None:assess(a.root,a.panel)
    else:collect(a.root,a.panel,a.cell)
