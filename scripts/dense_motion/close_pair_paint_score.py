"""Compare new close-pair detector lessons on independent six-paint physical scenes."""
import argparse
from pathlib import Path
import json
import numpy as np
import torch
from dense_motion.color_detection_trace import match
from dense_motion.color_permutation_detection import load,partition,describe,draws
from dense_motion.close_pair_paint_fit import ARMS,DenseMotion


@torch.inference_mode()
def score(root,finished,interim=False):
    panels=[np.load(root/'held'/f'{c}.npz') for c in range(4)]
    ids=np.concatenate([b['ids'] for b in panels]);assert len(set(ids))==64 and (ids//1000000==450).all()
    paints=list(panels[0]['paints']);rd=draws(4,16,450883);stats={};effects={};gates={};archive={'ids':ids}
    for s in ((0,) if interim else (0,1)):
        nets={'current':load(root.parent/'near-pair-fit',s,'near'),'prior_paint':load(root.parent/'paint-diversity',s,'paint')}
        if finished:
            for arm in ARMS:
                for step in (1500,6000):
                    net=DenseMotion().eval();net.load_state_dict(torch.load(root/('interim' if interim else 'results')/f'{s}-{arm}-{step}.pt',weights_only=True,map_location='cpu'))
                    nets[f'{arm}-{step}']=net
        for c,b in enumerate(panels):
            frames,truth,empty,keep=[b[k] for k in ('frames','truth','empty','keep')];np.testing.assert_array_equal(b['paints'],paints)
            for i,tag in enumerate(paints):
                obs=frames[:,i].reshape(-1,128,128,3);delta=abs(obs.astype(np.int16)-np.repeat(empty,2,axis=0)).max(-1)>10
                for method,net in nets.items():
                    scores=net(torch.from_numpy(obs)).numpy();rows=[]
                    for j,logits in enumerate(scores):
                        masks=partition(logits,keep[j//2])[0];masks=masks[(masks&delta[j]).sum((1,2))>=.5*masks.sum((1,2))]
                        rows.append(match(masks,truth[j//2,i,j%2]))
                    k=f'{s}_{tag}_{method}';archive.setdefault(k,np.zeros((64,2,3),int))[16*c:16*(c+1)]=np.array(rows).reshape(16,2,3)
        def hit(tag,method):
            x=archive[f'{s}_{tag}_{method}'];return ((x[:,:,0]==6)&(x[:,:,1]==0)).all(1)
        for tag in paints:
            for method in nets:
                k=f'{s}_{tag}_{method}';x=archive[k]
                stats[k]=dict(joint=describe(hit(tag,method),rd),recall=describe(x[:,:,0].mean(1)/6,rd),extras=describe(x[:,:,1].mean(1),rd))
        if finished:
            for arm in ARMS:
                method=f'{arm}-6000'
                for tag in paints:
                    for other in ('separate-6000','current'):
                        effects[f'{s}_{tag}_{method}_vs_{other}']=describe(hit(tag,method).astype(float)-hit(tag,other),rd)
                gains=np.mean([hit(tag,method).astype(float)-hit(tag,'separate-6000') for tag in ('blue','magenta','coral','teal')],0)
                k=f'{s}_{arm}';g=effects[k+'_gain']=describe(gains,rd)
                gates[k+'_gain']=bool(g[0]>=.10 and g[1]>0)
                gates[k+'_useful']=bool(all(hit(tag,method).mean()>=.75 for tag in paints if tag!='gray') and effects[f'{s}_familiar_{method}_vs_current'][0]>=-.05)
    tag='interim' if interim else ('final' if finished else 'baseline')
    np.savez_compressed(root/f'{tag}-layouts.npz',**archive);(root/f'{tag}.json').write_text(json.dumps(dict(systems=stats,effects=effects,gates=gates),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--finished',action='store_true');p.add_argument('--interim',action='store_true');a=p.parse_args();score(a.root,a.finished or a.interim,a.interim)
