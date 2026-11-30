"""Can fitting the available touch labels fix the remaining training-layout errors?"""
import argparse,json
from pathlib import Path
import numpy as np
import torch

from dense_motion.group_consistency import correct
from dense_motion.learn_directional_motion import features,indexed
from dense_motion.motion_specific_candidates import reachable
from dense_motion.passive_contact_score import load_reader
from dense_motion.passive_proposal_ceiling import outcome
from dense_motion.passive_contact_data import read
from dense_motion.selected_contact_lessons import folder


@torch.inference_mode()
def audit(root):
    home=root.parent
    cuts=json.loads((home/'contact-unscreened-507/first-cuts.json').read_text())['all']
    heads=[load_reader(home/'selected-contact-lessons/results'/f'{s}-mixed_vector-8000.pt') for s in (0,1)]
    reference=json.loads((root/'lateral.json').read_text())['systems']
    names=('original','recorded_touch','ideal_trained','ideal_untrained','possible')
    results={key:dict.fromkeys(names,0) for key in reference}
    for cell,rank in np.ndindex(4,24):
        ident=509000000+cell*200000+rank*1000
        files=[folder(home,m)/f'{ident}.pkl.gz' for m in ('radial','lateral','touch')]
        assert all(f.exists() for f in files)
        ra,la,(_,teacher)=map(read,files)
        sign=(-1,1)[(rank+cell)%2]
        layout={}
        for k,r in la['rows'].items():
            s,q=k[:2]
            key=f'{s}_{q}'
            assert (r['tr']>=0).all() and np.array_equal(r['tr'],la['rows'][s,1-q,*k[2:]]['tr'])
            base=heads[s](torch.from_numpy(features(r))).numpy()>0
            a,b=[indexed(movie,teacher,cuts,sign,k)[0] for movie in (ra,la)]
            trained=np.zeros(len(base),bool)
            actual=base.copy()
            for pair in a.keys() & b.keys():
                i,y,_=b[pair]
                assert a[pair][1]==y
                trained[i]=True;actual[i]=bool(y)
            good=correct(r,base)
            touch=correct(r,actual)
            possible=good or outcome(r)=='possible'
            certified=good or (possible and reachable(r,base,trained))
            missing=good or (possible and reachable(r,base,~trained))
            assert not touch or certified
            layout[key]=layout.get(key,np.ones(5,bool)) & [good,touch,certified,missing,possible]
        for key,row in layout.items():
            for name,value in zip(names,row):
                results[key][name]+=int(value)
    for key,v in results.items():
        assert v['original']==reference[key]['heads']['adapted']['complete'] and v['possible']==reference[key]['possible']
    return results


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args()
    (a.root/'repair.json').write_text(json.dumps(audit(a.root),indent=2)+'\n')
