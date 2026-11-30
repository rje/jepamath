"""Trace availability of a matched touch lesson on low-confidence observed pairs."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from dense_motion.learn_directional_motion import features,indexed
from dense_motion.passive_contact_data import accepted_contacts,read
from dense_motion.passive_contact_score import load_reader
from dense_motion.selected_contact_lessons import folder


@torch.inference_mode()
def audit(home):
    cuts=json.loads((home/'contact-unscreened-507/first-cuts.json').read_text())['all']
    models=[load_reader(home/'directional-lesson-517/results'/f'{s}-mixed_vector-8000.pt') for s in (0,1)]
    stats={}
    layouts=0
    for cell,rank in np.ndindex(4,24):
        ident=509000000+cell*200000+rank*1000
        files=[folder(home,p)/f'{ident}.pkl.gz' for p in ('radial','lateral','touch')]
        if not all(f.exists() for f in files):
            assert all(f.exists() or f.with_name(f'{ident}.rejected').exists() for f in files)
            continue
        radial,lateral,(_,touch)=map(read,files)
        layouts+=1
        sign=(-1,1)[(rank+cell)%2]
        for key in radial['rows']:
            s,q,t,d,w=key
            offered=[indexed(arm,touch,cuts,sign,key)[0] for arm in (radial,lateral)]
            common=offered[0].keys() & offered[1].keys()
            for m,arm in enumerate((radial,lateral)):
                row=arm['rows'][key]
                ids=[tuple(sorted(pair)) for pair in row['start']]
                freq=Counter(ids)
                unique=np.array([a>=0 and a!=b and freq[a,b]==1 for a,b in ids],dtype=bool)
                y,use=accepted_contacts(arm,touch,cuts,sign,s,q,w,row)
                certified=unique & np.isfinite(y)
                removal=unique & use
                paired=np.array([pair in common for pair in ids],dtype=bool)
                assert (paired<=removal).all() and (removal<=certified).all()
                scores=models[s](torch.from_numpy(features(row))).numpy()
                least=np.zeros(len(scores),bool)
                least[np.argsort(abs(scores),kind='stable')[:2]]=True
                wrong=row['known'] & ((scores>0)==row['target'])
                for name,take in [('all',np.ones(len(scores),bool)),('uncertain',least),('error',wrong),('uncertain_error',wrong & least)]:
                    v=stats.setdefault(f'{s}_{q}_{m}_{name}',Counter())
                    for stage,mask in [('seen',take),('unique_start',unique),('contact',certified),('removal',removal),('both_motions',paired)]:
                        v[stage]+=int((mask & take).sum())
    return dict(layouts=layouts,conditions=stats)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    args=parser.parse_args()
    (args.root/'coverage.json').write_text(json.dumps(audit(args.root.parent),indent=2)+'\n')
