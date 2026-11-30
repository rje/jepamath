"""Audit filmed disappearance labels on edges missed by qualified paired contact teaching."""
import argparse,json
from collections import Counter
from pathlib import Path
import numpy as np
import torch

from dense_motion.group_consistency import correct
from dense_motion.learn_directional_motion import features,indexed
from dense_motion.passive_contact_score import load_reader
from dense_motion.passive_contact_data import read
from dense_motion.selected_contact_lessons import folder


@torch.inference_mode()
def assess(root):
    home=root.parent;cuts=json.loads((home/'contact-unscreened-507/first-cuts.json').read_text())['all']
    heads=[load_reader(home/'selected-contact-lessons/results'/f'{s}-mixed_vector-8000.pt') for s in (0,1)]
    original={m:json.loads((home/'own-layout-detection'/f'{m}.json').read_text())['systems'] for m in ('radial','lateral')}
    stats={};pair=Counter();sources={}
    for cell,rank in np.ndindex(4,24):
        ident=509000000+cell*200000+rank*1000;f=f'{ident}.pkl.gz'
        ra,la,(_,touch)=[read(folder(home,arm)/f) for arm in ('radial','lateral','touch')]
        sign=(-1,1)[(rank+cell)%2];layout={}
        for key in la['rows']:
            s,q=key[:2]
            approved=[indexed(a,touch,cuts,sign,key)[0] for a in (ra,la)]
            common=approved[0].keys() & approved[1].keys()
            for j,(arm,m) in enumerate(zip((ra,la),('radial','lateral'))):
                r=arm['rows'][key];tag=f'{s}_{q}_{m}'
                assert (r['tr']>=0).all() and np.array_equal(r['tr'],arm['rows'][s,1-q,*key[2:]]['tr'])
                base=heads[s](torch.from_numpy(features(r))).numpy()>0
                covered=np.zeros(len(base),bool);same=r['y']==0
                for p in common:
                    i,y,_=approved[j][p];covered[i]=True
                    pair[s,'shared']+=1;pair[s,'touch_agrees']+=int(same[i]==bool(y))
                extra=(~covered)&np.isfinite(r['y'])
                known=extra&r['known']
                counts=stats.setdefault(tag,Counter())
                counts.update(added=int(extra.sum()),joined=int((extra&same).sum()),split=int((extra&~same).sum()),
                              attributable=int(known.sum()),agree=int((known&(same!=r['target'])).sum()),
                              abstained=int((~covered&~np.isfinite(r['y'])).sum()))
                if extra.any():sources.setdefault(tag,set()).add(ident)
                pred=np.where(extra,same,base)
                good=correct(r,base);observed=correct(r,pred)
                layout[tag]=layout.get(tag,np.ones(2,bool)) & [good,observed]
        for tag,(a,b) in layout.items():
            stats[tag].update(original=int(a),corrected=int(b),gains=int(b and not a),losses=int(a and not b))
    gates={};totals={}
    for s in (0,1):
        by=[stats[f'{s}_{q}_{m}'] for q in (0,1) for m in ('radial','lateral')]
        v=sum(by,Counter());ratio=v['attributable']/v['added'];agreement=v['agree']/v['attributable'];touch=pair[s,'touch_agrees']/pair[s,'shared']
        totals[s]=dict(added=v['added'],classes=[v['split'],v['joined']],attributable_fraction=ratio,agreement=agreement,touch_agreement=touch)
        tray,prom=by[1],by[3]
        gates[s]=bool(min(v['split'],v['joined'])>=100 and ratio>=.75 and min(agreement,touch)>=.95 and prom['corrected']-prom['original']>=6 and tray['corrected']-tray['original']>=-3)
        for q in (0,1):
            for m in ('radial','lateral'):
                tag=f'{s}_{q}_{m}';st=stats[tag];ref=original[m][f'{s}_{q}']
                assert st['original']==ref['heads']['adapted']['complete'] and st['corrected']<=ref['possible']
                st['possible']=ref['possible'];st['layouts_with_extra']=len(sources.get(tag,set()))
    return dict(systems=stats,totals=totals,seed_gates=gates,qualifies=all(gates.values()))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('root',type=Path);a=parser.parse_args()
    (a.root/'qualification.json').write_text(json.dumps(assess(a.root),indent=2)+'\n')
