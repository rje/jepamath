"""Trace worked-example selection with a single change to the product candidate."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from dense_motion.quantity_product_transfer import repeat
from dense_motion.quantity_sign_compare import logits
from dense_motion.quantity_sign_exam import compare_heads,winners
from dense_motion.quantity_three_signs import frozen_operations


@torch.inference_mode()
def run(home):
    dest=home/'quantity-sign-870';audit=json.loads((dest/'audit.json').read_text())
    if np.min(np.array(audit['per_fact'])[:,:,-1])!=1:raise ValueError('Given-meaning query responses require a separate trace')
    with np.load(dest/'scores.npz') as z:ids,obs,decks=z['ids'],z['obs'],z['decks']
    cells=ids%1000000//10000;idx=np.arange(len(audit['expected']));m=np.array(audit['expected'])
    with np.load(home/'quantity-binary-addition/results/binary.npz') as z:weights=z['weights']
    result=[];traces=[]
    for s in (0,1):
        expert=frozen_operations(home,s);net,_=compare_heads(home/'quantity-sign-compare',s,audit['arm'])
        panels=[];detail=[]
        for i in range(len(ids)):
            calids=np.flatnonzero(cells!=cells[i]);e=np.repeat(obs[i,:,s],len(calids),0)
            cards=np.tile(decks[calids,s],(len(m),1));v=expert(cards,e[:,0],e[:,1]);sw=expert(cards,e[:,1],e[:,0])[:,2]
            sup=repeat(weights[s,0],e[:,0],e[:,1],False);masks=[]
            for k,last in enumerate((v[:,2],sw,sup)):
                cand=v.copy();cand[:,2]=last
                scores=winners(logits(net,audit['arm'],torch.tensor(e,dtype=torch.float32),torch.tensor(cand,dtype=torch.float32)).numpy())
                aligned=np.repeat(m,len(calids));credit=scores[np.arange(len(e)),aligned]*np.all(e>0,1)
                masks.append(credit.reshape(len(m),-1).mean(1))
                if i==0:
                    for t in np.where(m==2)[0]:
                        j=t*len(calids);detail.append(dict(fact=audit['triples'][t],method=k,
                            candidates=[None if not np.isfinite(z) else float(z) for z in cand[j]],chosen=np.flatnonzero(scores[j]).tolist()))
            panels.append(masks)
        result.append(np.mean(panels,0));traces.append(detail)
    score=np.array(result)
    np.testing.assert_allclose(score[:,0],np.array(audit['correct_meaning']))
    d=dict(methods=['unchanged','swapped factor roles','supplied progress'],all_case_mean=score.mean(-1).tolist(),by_fact=score.tolist(),
           lost=[[(score[s,k]<score[s,0]).sum().item() for k in (1,2)] for s in (0,1)],
           gained=[[(score[s,k]>score[s,0]).sum().item() for k in (1,2)] for s in (0,1)],product_traces=traces)
    (dest/'component-trace.json').write_text(json.dumps(d,indent=2)+'\n');print(d['all_case_mean'],d['gained'],d['lost'])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path);run(p.parse_args().home.resolve())
