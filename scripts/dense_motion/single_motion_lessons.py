"""Audit independently certified sideways lessons omitted from paired-motion training."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from dense_motion.learn_directional_motion import features,indexed
from dense_motion.passive_contact_data import read
from dense_motion.passive_contact_score import load_reader
from dense_motion.selected_contact_lessons import folder


@torch.inference_mode()
def audit(home):
    cuts=json.loads((home/'contact-unscreened-507/first-cuts.json').read_text())['all']
    nets=[load_reader(home/'directional-lesson-517/results'/f'{s}-mixed_vector-8000.pt') for s in (0,1)]
    cells=np.zeros((96,2,2,2,2,3),int)  # layout, seed, coating, added, class, n / correct labels / reader errors
    excluded=Counter()
    for cell,rank in np.ndindex(4,24):
        j=cell*24+rank
        ident=509000000+cell*200000+rank*1000
        files=[folder(home,m)/f'{ident}.pkl.gz' for m in ('radial','lateral','touch')]
        if not all(f.exists() for f in files):
            assert all(f.exists() or f.with_name(f'{ident}.rejected').exists() for f in files)
            continue
        ra,la,(_,contact)=map(read,files)
        sign=(-1,1)[(rank+cell)%2]
        for k,r in la['rows'].items():
            s,q=k[:2]
            a,b=[indexed(arm,contact,cuts,sign,k)[0] for arm in (ra,la)]
            raw=Counter(tuple(sorted(pair)) for pair in ra['rows'][k]['start'])
            pred=nets[s](torch.from_numpy(features(r))).numpy()>0
            for pair,(i,y,lift) in b.items():
                new=int(pair not in a)
                if new:
                    reason='missing' if raw[pair]==0 else 'ambiguous' if raw[pair]>1 else 'not_certified'
                    excluded[f'{s}_{q}_{reason}']+=1
                cells[j,s,q,new,y]+=[1,y==lift,pred[i]!=y]
    results={}
    gates=[]
    boot=np.random.default_rng(522601).integers(96,size=(10000,96))
    for s in (0,1):
        for name,arr in [('tray',cells[:,s,0]),('prominent',cells[:,s,1]),('both',cells[:,s].sum(1))]:
            entry={}
            for new,arm in enumerate(('paired','added')):
                by_group=arr[:,new] # layout, class, totals
                by_layout=by_group.sum(1)
                counts,corr,errors=by_layout.sum(0)
                present=by_layout[:,0]>0
                rates=np.divide(by_layout[:,1],by_layout[:,0],out=np.zeros(96),where=present)
                denom=present[boot].sum(1)
                boots=rates[boot].sum(1)[denom>0]/denom[denom>0]
                entry[arm]=dict(rows=int(counts),layout_count=int(present.sum()),classes=by_group.sum(0)[:,0].tolist(),
                                row_agreement=float(corr/max(1,counts)),layout_agreement=float(rates[present].mean()),
                                interval=np.quantile(boots,[.025,.975]).tolist(),error=float(errors/max(1,counts)))
            # Reweight the matched pool to the added pool's layout, coating and class composition.
            source=cells[:,s,:,1,:,0]
            ref=cells[:,s,:,0]
            if name!='both':
                q=int(name=='prominent');source=source[:,q:q+1];ref=ref[:,q:q+1]
            supported=ref[...,0]>0
            weights=source*supported
            error_rate=ref[...,2]/np.maximum(1,ref[...,0])
            added_err=cells[:,s,:,1,:,2]
            if name!='both':added_err=added_err[:,q:q+1]
            n=int(weights.sum())
            entry['matched_control']=dict(supported_rows=n,weighted_error=float((error_rate*weights).sum()/max(1,n)),
                                          added_error=float((added_err*supported).sum()/max(1,n)))
            if name=='both':
                v=entry['added'];ctrl=entry['matched_control']
                gates.append(bool(v['row_agreement']>=.90 and v['layout_agreement']>=.90 and v['interval'][0]>.85
                                  and v['layout_count']>=16 and min(v['classes'])>=20 and ctrl['added_error']>ctrl['weighted_error']))
            results[f'{s}_{name}']=entry
    return dict(attempted=96,conditions=results,radial_exclusion=excluded,seed_gates=gates,qualifies=all(gates))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);args=p.parse_args()
    (args.root/'quality.json').write_text(json.dumps(audit(args.root.parent),indent=2)+'\n')
