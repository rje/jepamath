"""Score multi-edge context against the matched local head on complete physical groups."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from dense_motion.group_consistency import correct
from dense_motion.learn_directional_motion import features
from dense_motion.localized_probes import read
from dense_motion.neighbor_context import MOTIONS,Reader,adjacency
from dense_motion.passive_contact_score import load_reader


@torch.inference_mode()
def score_layouts(panel,n,arms,folder,predict):
    values=np.zeros((n,2,2,2,arms),dtype=bool)
    verified=np.zeros(2,int)
    for i in range(n):
        cell,rank=divmod(i,n//4);ident=panel*1000000+cell*200000+rank*1000
        for m,motion in enumerate(MOTIONS):
            path=folder(motion)/f'{ident}.pkl.gz'
            if not path.exists():
                assert path.with_name(f'{ident}.rejected').exists();continue
            rows=read(path)['rows']
            if any((v['tr']<0).any() or not np.array_equal(v['tr'],rows[s,1-q,t,d,w]['tr']) for (s,q,t,d,w),v in rows.items()):
                continue
            values[i,m]=True;verified[m]+=1
            for (s,q,t,d,w),r in rows.items():
                x=torch.from_numpy(features(r))
                adj=torch.from_numpy(adjacency(r['pair'])).float()[None]
                pred=predict(s,x,adj)
                values[i,m,s,q]&=[correct(r,v.numpy()>0) for v in pred]
    return values,verified


@torch.inference_mode()
def assess(root,panel):
    home=root.parent
    n=96 if panel==512 else 64
    heads={}
    for s in (0,1):
        heads[s,'wider']=load_reader(home/'additional-removal-lessons/results'/f'{s}-extra-8000.pt')
        for arm in ('local','context'):
            ck=torch.load(root/'results'/f'{s}-{arm}.pt',map_location='cpu',weights_only=True)
            net=Reader(len(ck['center']),arm=='context')
            net.load_state_dict(ck);heads[s,arm]=net.eval()
    def predict(s,x,adj):
        return [heads[s,'wider'](x),*[heads[s,arm](x[None],adj)[0] for arm in ('local','context')]]
    values,verified=score_layouts(panel,n,3,lambda m:home/f'stopping-{panel}-{m}',predict)
    boot=np.random.default_rng(panel).integers(n,size=(10000,n));summary={}
    for m,s,q in np.ndindex(2,2,2):
        scores=values[:,m,s,q].astype(int)
        out=dict(complete=scores.sum(0).tolist())
        for j,arm in enumerate(('wider','local')):
            diff=scores[:,2]-scores[:,j]
            out['vs_'+arm]=[int(diff.sum()),*np.quantile(diff[boot].sum(1),[.025,.975]).tolist()]
        summary[f'{MOTIONS[m]}_{s}_{q}']=out
    if panel==512:
        ref=json.loads((home/'learning-to-stop-extra/512-score.json').read_text())
        assert all(v['complete'][0]==ref['systems'][k]['zero'] for k,v in summary.items())
    practical=bool(min(verified)>=(90 if panel==512 else 61))
    for s in (0,1):
        primary=summary[f'lateral_{s}_1']
        practical &= min(primary['vs_local'][0],primary['vs_wider'][0])>=6 and primary['vs_local'][1]>0
        for key in (f'radial_{s}_1',f'lateral_{s}_0'):
            practical &= min(summary[key]['vs_local'][0],summary[key]['vs_wider'][0])>=-3
    absolute=all(v['complete'][2]>=int(.75*n) for v in summary.values())
    np.savez_compressed(root/f'{panel}-layouts.npz',complete=values)
    return dict(panel=panel,layouts=n,verified=verified.tolist(),order=['wider','local','context'],systems=summary,
                practical=bool(practical),absolute=absolute,qualifies=bool(practical and (panel==512 or absolute)))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('panel',type=int,choices=(512,526,527));a=p.parse_args()
    (a.root/f'{a.panel}.json').write_text(json.dumps(assess(a.root,a.panel),indent=2)+'\n')
