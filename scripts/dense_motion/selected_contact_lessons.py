"""Collect ordinary movies and their contact lesson with the same frozen regions."""
import argparse
from functools import partial
import json
from pathlib import Path

import numpy as np

from dense_motion.initial_scale_confirmation import choose, multiscale
from dense_motion.learn_directional_motion import indexed
from dense_motion.local_contact import collect as contact
from dense_motion.passive_contact_data import collect, fixed_film, read
from dense_motion.sideways_contact_transfer import render


def folder(home, arm):
    return home/f'selected-lesson-509-{arm}'


def gather(home, arm, cell, ranks):
    dest = folder(home,arm)
    dest.mkdir(exist_ok=True)
    limits = json.loads((home/'observed-size-marker/locked.json').read_text())['threshold']
    opts = dict(marker_readout=multiscale,select_marker=partial(choose,limits=limits))
    for rank in ranks:
        if arm == 'touch':
            contact(dest,509,cell,rank%2,first_draw=True,only_rank=rank,**opts)
        else:
            collect(dest,509,cell,rank%2,only_rank=rank,renderer=fixed_film if arm=='radial' else render,
                    include_direction=True,**opts)


def audit(home, ranks):
    cuts = json.loads((home/'contact-unscreened-507/first-cuts.json').read_text())['all']
    totals = np.zeros((2,2,2,2,2),int)  # seed, enlarged, motion, class, observations / agreements
    represented = [set(),set()]
    for cell in range(4):
        for rank in ranks:
            ident=509000000+cell*200000+rank*1000
            files = [folder(home,a)/f'{ident}.pkl.gz' for a in ('radial','lateral','touch')]
            if not all(f.is_file() for f in files):
                assert all(f.is_file() or f.with_name(f'{ident}.rejected').is_file() for f in files)
                continue
            ra,la,(_,teacher)=map(read,files)
            assert ra['starts']==la['starts'] and ra['scale_choices']==la['scale_choices']
            sign=(-1,1)[(rank+cell)%2]
            for key in ra['rows']:
                s,q=key[:2]
                enlarged = int(ra['scale_choices'][s,q][0])
                a,b=[indexed(v,teacher,cuts,sign,key)[0] for v in (ra,la)]
                for pair in a.keys() & b.keys():
                    y=a[pair][1]
                    assert b[pair][1]==y
                    represented[s].add(ident)
                    for m,entry in enumerate((a[pair],b[pair])):
                        totals[s,enlarged,m,y]+= [1,int(entry[2]==y)]
    results={}
    for s in (0,1):
        conditions={}
        for name,counts in [('all',totals[s].sum(0)),('enlarged',totals[s,1])]:
            classes=counts[:,:,0]
            agree=counts[:,:,1].sum(1)/np.maximum(1,classes.sum(1))
            threshold=40 if name=='all' else 20
            conditions[name]=dict(class_rows=classes.tolist(),agree=agree.tolist(),
                                  qualifies=bool(classes.min()>=threshold and agree.min()>=.95))
        results[s]=dict(layouts=len(represented[s]),conditions=conditions,
                        qualifies=bool(len(represented[s])>=.90*4*len(ranks) and all(v['qualifies'] for v in conditions.values())))
    return results


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('home',type=Path)
    p.add_argument('arm',choices=('touch','radial','lateral','audit'))
    p.add_argument('--cell',type=int)
    p.add_argument('--full',action='store_true')
    a=p.parse_args()
    ranks=range(24 if a.full else 4)
    if a.arm=='audit':
        report=audit(a.home,ranks)
        name='full' if a.full else 'pilot'
        (a.home/'selected-contact-lessons'/f'{name}.json').write_text(json.dumps(report,indent=2)+'\n')
    else:
        gather(a.home,a.arm,a.cell,ranks)
