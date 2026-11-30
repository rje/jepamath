"""Score independently filmed pairs, material retention, and gated four-place transfer."""
from pathlib import Path
import argparse,json
import numpy as np
import torch
from dense_motion.near_pair_film import NAMES, window, load,partition,matched,describe,draws
from dense_motion.evaluate import cache as retention
from dense_motion.background_score import geometry
from dense_motion.glimpse_pack import main as four_pack
from dense_motion.four_covers import run as four_score
from inventory_static.model import sha

ARMS=('wide','near')


@torch.inference_mode()
def cache(root,c,confirmation):
    if confirmation:
        q=json.loads((root/'summary.json').read_text())
        assert q['qualify']
        for name,expected in q['weights'].items():assert sha(root/'results'/name)==expected
        for arm in ARMS:four_pack(root,c,'confirmation',checkpoint_root=root,arm=arm,target=root/arm)
        return
    src=root.parent/'near-pair-held'/f'cell-{c}'
    rows=json.loads((src/'manifest.json').read_text())['rows']
    assert len(rows)==16 and all(v['seed']//1000000==394 for v in rows)
    nets={(s,a):load(root.parent/'thin-motion' if a=='thin' else root,s,a) for s in (0,1) for a in (*ARMS,'thin')}
    data={}
    for row in rows:
        with np.load(src/f"{row['seed']}.npz") as z:
            ims=np.stack([z[k][0,0] for k in NAMES])
            for (s,arm),net in nets.items():
                regs=[partition(log,window(z))[0] for log in net(torch.from_numpy(ims)).numpy()]
                hit=[len(a)==len(z[k+'_masks']) and matched(a,z[k+'_masks']).all() for a,k in zip(regs,NAMES,strict=True)]
                data.setdefault(f'{s}_{arm}',[]).append(hit)
    np.savez_compressed(root/f'pair-{c}.npz',**data)
    retention(root,c,False,ARMS)


def summary(root,confirmation):
    if confirmation:
        for arm in ARMS:
            four_score(root/arm,weights=root.parent/'revisit-gate/results/weights.npz',base=395)
        return
    rd=draws(4,16,394099)
    q=dict(pair={},stock={},gates={})
    for s in (0,1):
        data={}
        for arm in (*ARMS,'thin'):
            data[arm]=np.concatenate([np.load(root/f'pair-{c}.npz')[f'{s}_{arm}'] for c in range(4)]).astype(float)
            q['pair'][f'{s}_{arm}']={k:describe(data[arm][:,i],rd) for i,k in enumerate(NAMES)}
        for cmp in ('wide','thin'):
            gain=describe(data['near'][:,1]-data[cmp][:,1],rd)
            q['pair'][f'{s}_gain_{cmp}']=gain
            if s==1:q['gates']['better_'+cmp]=gain[0]>=.15 and (cmp=='thin' or gain[1]>0)
        near=q['pair'][f'{s}_near']
        if s==0:q['gates']['seed0_near']=near['near'][0]>=.95
        q['gates'][f'{s}_wide_rigid']=all(near[k][0]>=.95 for k in ('wide','rigid'))
        st=q['stock'][s]=geometry(root,s,ARMS,'near')
        q['gates'][f'{s}_retention']=st['gain_thin'][1]>-.05 and st['near']['low_stock'][0]>.90
    q['qualify']=all(q['gates'].values())
    q['weights']={p.name:sha(p) for p in sorted((root/'results').glob('*.pt'))}
    assert len(q['weights'])==4
    (root/'summary.json').write_text(json.dumps(q,indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path);p.add_argument('--cell',type=int);p.add_argument('--confirmation',action='store_true')
    a=p.parse_args()
    if a.cell is None:summary(a.root,a.confirmation)
    else:cache(a.root,a.cell,a.confirmation)
