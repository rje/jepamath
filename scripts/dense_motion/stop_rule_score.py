"""Validate learned hierarchy stopping against global and proposal-only controls."""
import argparse,json
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch

from dense_motion.localized_probes import read
from dense_motion.stop_rule_fit import teach_choice


def choose(x,zero,weight):
    scores=x[:,:len(weight)]@weight
    candidates=np.flatnonzero(scores>=scores.max()-1e-12)
    return candidates[np.abs(candidates-zero).argmin()]


def assess(root,panel,teacher_prefix='stop-teacher'):
    home=root.parent
    ql=json.loads((root/'quality.json').read_text())
    cuts=ql['global_cutoffs']
    names=('zero','global','shape','full','teacher','hierarchy_limit')
    weights={}
    for s in (0,1):
        for a in ('shape','full'):
            weights[s,a]=torch.load(root/'results'/f'{s}-{a}.pt',map_location='cpu',weights_only=True)['weight'].numpy()
    layouts=96 if panel in (511,512) else 64
    bootstrap=np.random.default_rng(panel).integers(layouts,size=(10000,layouts))
    summary={};verified={}
    for m in ('radial','lateral'):
        folder=home/f'{teacher_prefix}-{panel}-{m}'
        data=defaultdict(list);strata=defaultdict(list);verified[m]=0
        for cell,rank in np.ndindex(4,layouts//4):
            ident=panel*1000000+cell*200000+rank*1000;path=folder/f'{ident}.pkl.gz'
            valid={f'{s}_{q}':np.ones(len(names),bool) for s,q in np.ndindex(2,2)}
            if path.exists():
                rows=read(path);verified[m]+=1
                per=defaultdict(list)
                for (s,q,t,d,w),r in rows.items():
                    zero=r['zero']
                    indices=[zero,(r['cut']>cuts[s]).sum(),*[choose(r['x'],zero,weights[s,a]) for a in ('shape','full')]]
                    # All deployable choices have now been made, before inspecting filmed responses or scoring references.
                    vals=np.r_[r['right'][indices],r['right'][teach_choice(r)],r['right'].any()]
                    valid[f'{s}_{q}'] &= vals
                    if r['part_count']==4 and r['physical_count'] in (2,3):
                        per[s,q,r['physical_count']].append(vals)
                for key,rows in per.items():strata[key].append(np.mean(rows,axis=0))
            else:
                assert path.with_name(f'{ident}.rejected').exists()
                for v in valid.values():v[:]=False
            for k,row in valid.items():data[k].append(row)
        for s,q in np.ndindex(2,2):
            k=f'{s}_{q}';arr=np.array(data[k],int);stats={}
            for j,a in enumerate(names):
                stats[a]=int(arr[:,j].sum())
            for j,a in enumerate(names[:3]):
                diff=arr[:,3]-arr[:,j]
                stats['vs_'+a]=[int(diff.sum()),*np.quantile(diff[bootstrap].sum(1),[.025,.975]).tolist()]
            stats['intermediate_grouping']={str(k):np.mean(strata[s,q,k],axis=0).tolist() for k in (2,3)}
            summary[f'{m}_{k}']=stats
    gates={}
    for s in (0,1):
        primary=summary[f'lateral_{s}_1']
        gates[s]=bool(primary['vs_zero'][0]>=6 and primary['vs_global'][0]>=6 and primary['vs_global'][1]>0 and
                      primary['vs_shape'][0]>0 and summary[f'radial_{s}_1']['vs_zero'][0]>=-3 and
                      summary[f'lateral_{s}_0']['vs_zero'][0]>=-3 and min(verified.values())>=int(np.ceil(.9*layouts)))
    absolute=all(v['full']>=48 for v in summary.values()) if panel==524 else None
    qualifies=all(gates.values()) and (panel!=524 or (absolute and min(verified.values())>=61))
    return dict(panel=panel,layouts=layouts,verified=verified,systems=summary,seed_gates=gates,
                absolute=absolute,qualifies=bool(qualifies),order=names)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('panel',type=int);p.add_argument('--wider',action='store_true');a=p.parse_args()
    (a.root/f'{a.panel}-score.json').write_text(json.dumps(assess(a.root,a.panel,"stop-extra-teacher" if a.wider else "stop-teacher"),indent=2)+'\n')
