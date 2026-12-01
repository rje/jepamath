"""Distinguish lost held-out transfer from a mismatch already visible in the teaching objective."""
import argparse,json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
from dense_motion.integrated_ownership_fit import predict_logits
from dense_motion.repaint_folded_transfer import load_rows
from dense_motion.connector_coat_data import label_graph
from dense_motion.shared_ownership_fit import partition

FIELDS=('known_pairs','unassigned_pairs','raw_fixed','raw_broken','decoded_fixed','decoded_broken',
        'endpoint_queries','original_exact','integrated_exact','exact_fixed','exact_broken')


def inspect(root,family,p,bank):
    torch.set_num_threads(1);home=root.parent;panel=int(family[-3:])
    base=root if panel==658 else home/'repaint-folded-teaching'
    reference=load_rows(base/str(panel)/(p.stem+'.pkl.gz'))
    with np.load(p) as z:
        key,meta,y,x=z['key'],z['meta'],z['y'],z['x']
        idx=z['banks'].tolist().index(bank)
        l=z['legacy'][:,idx:idx+1];new=z['shared'][:,idx:idx+1]
    seed=np.repeat(key[:,-2],np.diff(meta[:,0],prepend=0));scores=np.zeros(len(y),np.float32)
    for s in (0,1):
        use=seed==s;scores[use]=predict_logits(root,(bank,),s,'integrated',x[use],l[use],new[use])
    hits=np.ones((2,2,2,2),bool);freq=np.zeros((2,2,2,len(FIELDS)),int)
    raw0=l[:,0,0]>0;off=0;lo=0
    for (g,q,t,w,s,d),(hi,end,num) in zip(key,meta,strict=True):
        old=raw0[lo:hi];v=scores[lo:hi];raw=v>0;target=y[lo:hi]
        n=end-off;pairs=np.transpose(np.triu_indices(n,1));group=partition(n,v)
        pred=group[pairs[:,0]]==group[pairs[:,1]]
        row=reference[g,0,q,t,s,d,w];assert n==row['n'] and num==len(set(row['tr']))
        # Old pair labels form a full equivalence relation.
        old_groups=n-sum(bool(old[pairs[:,1]==i].any()) for i in range(n))
        ok=[]
        for edges,count in ((old,old_groups),(pred,len(set(group)))):
            ok.append(count==num and label_graph(n,pairs,edges,row['anchor'],row['ov'],row['area'],row['tr']))
        hits[g,s,q]&=ok
        known=target>=0;original=(old==target)&known
        def fixed_broken(a):return [((a==target)&known&~original).sum(),((a!=target)&original).sum()]
        freq[g,s,q]+=[known.sum(),(~known).sum(),*fixed_broken(raw),*fixed_broken(pred),1,*ok,
                      bool(ok[1] and not ok[0]),bool(ok[0] and not ok[1])]
        off=end;lo=hi
    return hits,freq


def run(root):
    assert not json.loads((root/'training.json').read_text())['qualified']
    sets={}
    for bank in (612,614):
        for group in ('teaching','development'):
            family=f'folded{658 if group=="teaching" else 1226-bank}'
            paths=sorted((root/'evidence'/family).glob('[0-9]*.npz'))
            with ProcessPoolExecutor(8) as pool:
                futures=[pool.submit(inspect,root,family,p,bank) for p in paths]
                both=[job.result() for job in futures]
            hit,freq=(np.stack(x).sum(0) for x in zip(*both,strict=True))
            if group=='development':
                checked=json.loads((root/'training.json').read_text())[family]
                np.testing.assert_array_equal(hit[...,0],checked['previous'])
                np.testing.assert_array_equal(hit[...,1],np.asarray(checked['complete'])[...,0])
            sets[f'{bank}-{group}']=dict(panel=family,layouts=len(paths),complete=hit.tolist(),counts=freq.tolist())
    (root/'folded-audit.json').write_text(json.dumps(dict(fields=FIELDS,sets=sets),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);run(p.parse_args().root)
