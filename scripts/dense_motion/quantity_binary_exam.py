"""Test a second input, held sums, and operand changes using independently taught cards."""
import argparse
import json
from pathlib import Path

import numpy as np

from dense_motion.quantity_union_inputs import PAIRS


def teach(root,bank):
    a=json.loads((root/'admission.json').read_text())
    if not a['qualified']:
        raise ValueError('Insufficient visible physical scenes')
    ids=np.array(a['selected']).reshape(-1,2)
    rng=np.random.default_rng(bank)
    mem=[];maps=[];origins=[]
    for i,layouts in enumerate(ids):
        assert layouts[0]//10000==layouts[1]//10000
        roles=[[],[],[]];occurrences=[]
        for r,ident in enumerate(layouts):
            with np.load(root/'values'/f'{ident}.npz') as z:
                for col,key in enumerate(('left','right','union')):
                    if col<2:
                        pool=np.array(PAIRS[:6])[:,col];levels=(2,3,4)
                    else:
                        pool=np.array([4,5,5,6,6,6,7,8]);levels=(4,5,6,7,8)
                    source=z[key] if col<2 else np.concatenate([z['union'],z['larger']])
                    index=[]
                    for n in levels:
                        options=np.flatnonzero(pool==n)
                        index.append(int(options[(2*i+r)%len(options)]))
                    roles[col].append(source[index].mean(1))
                    occurrences.append(index)
        labels=[rng.permutation(len(row[0])) for row in roles]
        mem.append([np.mean(row,axis=0)[np.argsort(label)] for row,label in zip(roles,labels)])
        maps.append(labels);origins.append(occurrences)
    return mem,maps,ids,origins


def run(home,bank):
    root=home/f'quantity-binary-{bank}'
    target=home/'quantity-binary-addition'
    dest=target/('development' if bank==760 else 'independent')
    dest.mkdir(exist_ok=True)
    with np.load(target/'results/binary.npz') as z:w=z['weights']
    mem,maps,ids,origins=teach(root,bank)
    cells=(ids[:,0]%1000000)//10000
    problems=[*PAIRS,(4,3)]
    methods=['physical unions','shuffled unions','copy left','copy right','double left','double right','supplied sum']
    rows=[];triplets=[];examples=[]
    for i,mi in enumerate(mem):
        for j,mj in enumerate(mem):
            if cells[j]==cells[i]:continue
            for k,mk in enumerate(mem):
                if cells[k] in (cells[i],cells[j]):continue
                hits=[];choices=[]
                for a,b in problems:
                    x=mi[0][maps[i][0][a-2]];y=mj[1][maps[j][1][b-2]]
                    learned=w[:,:,0]*x[:,None]+w[:,:,1]*y[:,None]+w[:,:,2]
                    pred=np.column_stack([learned,x,y,2*x,2*y,x+y])
                    dist=abs(pred[:,:,None]-mk[2].T[:,None,:])
                    win=dist==dist.min(-1,keepdims=True)
                    hits.append(win[:,:,maps[k][2][a+b-4]]/win.sum(-1))
                    choices.append((4+np.argsort(maps[k][2])[np.argmin(dist[:,0,:],axis=1)]).tolist())
                triplets.append([i,j,k]);rows.append(hits)
                if not examples:examples.append(dict(memories=[i,j,k],learned_choices=choices))
    hits=np.array(rows)
    accu=hits.mean(0)
    joint=np.stack([(hits[:,3]*hits[:,6]).mean(0),(hits[:,5]*hits[:,7]).mean(0)])
    held=accu[6:].mean(0)
    gain=held[:,0]-held[:,1:6].max(1)
    good=bool((accu[6:,:,0]>=.80).all() and (joint[:,:,0]>=.75).all() and (gain>=.20).all())
    d=dict(qualified=good,bank=bank,layouts=ids.size,lesson_triplets=len(rows),methods=methods,pairs=problems,
           axes='question, visual seed, method',accuracy=accu.tolist(),changes=['2+4 to 3+4','4+2 to 4+3'],
           joint=joint.tolist(),gain_over_best_control=gain.tolist(),examples=examples)
    (dest/'decision.json').write_text(json.dumps(d,indent=2)+'\n')
    (dest/'cards.json').write_text(json.dumps(dict(layouts=ids.tolist(),cameras=cells.tolist(),
         occurrences=origins,permutations=[[a.tolist() for a in deck] for deck in maps]),indent=2)+'\n')
    np.savez_compressed(dest/'comparisons.npz',triplets=triplets,hits=hits)
    print(bank,good,'held',accu[6:,:,0].tolist(),'contrasts',joint[:,:,0].tolist(),'advantage',gain.tolist(),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path)
    p.add_argument('bank',type=int,choices=[760,762])
    a=p.parse_args();run(a.home.resolve(),a.bank)
