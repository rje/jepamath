"""Test whether frozen physical grouping extends beyond the four native track slots."""
import argparse,json
from itertools import product
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from dense_motion.four_cap_transfer import build_chain,observed_pairs,load,Reject
from dense_motion.chain_length_score import measure,read,components,model,BindingModel,patch_scores,batch_scores,draws,describe


@torch.inference_mode()
def pack(root,c):
    nets=[load(root.parent/'near-pair-fit',s,'near') for s in (0,1)]
    banks=[{k:[] for k in ('ids','rows','pair','x','patch','y')} for net in nets];bad=Counter()
    for rank in range(16):
        for at in range(1000):
            ident=442000000+c*200000+rank*1000+at
            try:clips={(q,t,n):build_chain(ident,c,rank,(.85,1.15)[q],t,n,paired_five=True) for q,t,n in product((0,1),(0,1),(4,5))};break
            except Reject as e:bad[str(e)]+=1
        else:raise RuntimeError((c,rank,bad))
        for bank in banks:bank['ids'].append(ident)
        for (q,t,n),z in clips.items():
            if rank==c==q==0:np.savez_compressed(root/f'example-{t}-{n}.npz',movies=z['movies'])
            for s,b in enumerate(banks):
                for w,(num,pairs,x,rgb,y,known) in enumerate(observed_pairs(z,nets[s])):
                    b['rows'].append([ident,q,t,n,w,num,len(pairs),known]);b['pair'].extend(pairs)
                    b['x'].extend(x);b['patch'].extend(rgb);b['y'].extend(y)
    for s,b in enumerate(banks):np.savez_compressed(root/'held'/f'{c}-{s}.npz',**b)
    (root/f'cell-{c}.json').write_text(json.dumps(dict(ids=banks[0]['ids'],rejected=bad))+'\n')


def counts(bank,votes):
    ids=bank['ids'];assert len(set(ids))==64 and np.all(ids//1000000==442);idx={v:i for i,v in enumerate(ids)}
    data={(q,t,n):np.full((64,2**(n-1)),-1) for q,t,n in product((0,1),(0,1),(4,5))};pos=0
    for ident,q,t,n,w,num,k,known in bank['rows']:
        sl=slice(pos,pos+k);pos+=k
        dst=data[q,t,n];i=idx[ident];assert dst[i,w]==-1
        dst[i,w]=components(num,bank['pair'][sl][votes[sl]])[0]
    assert pos==len(votes) and all((p>=0).all() for p in data.values())
    return data


def score(root,finished):
    rd=draws(4,16,442517);records={};stats={};gates={}
    for s in (0,1):
        b=read(root/'held',s);records['ids']=b['ids'];votes={'departure':b['y']==0}
        for arm in (('start','both') if finished else ('start',)):
            folder,name=('start','mixed') if arm=='start' else ('results','both')
            w=torch.load(root.parent/'turn-nudge'/folder/f'{s}-{name}.pt',map_location='cpu',weights_only=True)
            m=BindingModel('raw').eval();a=model().eval()
            m.load_state_dict(w['motion']);a.load_state_dict(w['appearance'])
            votes[arm]=(batch_scores(m,b['x'])<.5)&(patch_scores(a,b['patch'],'full')<.5)
        for arm,v in votes.items():
            for (q,t,n),p in counts(b,v).items():
                key=f'{s}_{q}_{t}_{n}_{arm}';records[key]=p;val,gates[key]=measure(p,n,rd)
                words=np.array(list(product((0,1),repeat=n-1)));truth=1+words.sum(1);hit=p==truth
                subset=np.stack([hit[i,words[:,0 if i%2 else -1]==0] for i in range(64)]) if n==5 else hit
                val['matched_joint']=describe(subset.all(1),rd)
                val['by_count']={k:describe(hit[:,truth==k].mean(1),rd) for k in range(1,n+1)}
                stats[key]=val
    tag='final' if finished else 'baseline'
    (root/f'{tag}.json').write_text(json.dumps(dict(systems=stats,gates=gates),indent=2)+'\n')
    np.savez_compressed(root/f'{tag}-layouts.npz',**records)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--cell',type=int);p.add_argument('--finished',action='store_true')
    a=p.parse_args()
    if a.cell is None:score(a.root,a.finished)
    else:pack(a.root,a.cell)
