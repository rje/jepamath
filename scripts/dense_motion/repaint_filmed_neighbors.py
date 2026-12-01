"""Find plausible neighbor labels from co-departures across filmed configurations."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import pickle
import numpy as np
from dense_motion.group_consistency import correct
from dense_motion.repaint_extra_links import forest

LOCK='repaint-filmed-neighbor-lock.json'


def features(row):
    pairs=row['pair'];lengths=row['x'][:,0];values=[]
    for j,(a,b) in enumerate(pairs):
        nodes=[]
        for p in (a,b):
            member=(pairs==p).any(1)
            degree=int(member.sum());member[j]=False
            other=np.sort(lengths[member]);short=np.zeros(2)
            short[:min(2,len(other))]=other[:2]
            nodes.append((degree,*short))
        nodes.sort();values.append([lengths[j],*nodes[0],*nodes[1]])
    return np.array(values,dtype=np.float32).reshape(-1,7)


def start_prior(group):
    for r in group:
        np.testing.assert_array_equal(r['pair'],group[0]['pair'])
    y=np.stack([r['y'] for r in group])
    valid=np.isfinite(y).all(0)
    return ((y==0).mean(0)>=.5),valid


def end_prior(row,frequency):
    caps=np.full(row['n'],-1,int)
    for i in range(row['n']):
        ids=np.flatnonzero(row['anchor']==i)
        if len(ids)==1 and row['ov'][i,ids[0]]>.5*row['area'][ids[0]]:caps[i]=ids[0]
    assigned=caps[row['pair']]
    valid=(assigned>=0).all(1)
    prior=np.ones(len(valid),bool)
    prior[valid]=frequency[assigned[valid,0],assigned[valid,1]]>=.5
    return prior,valid


def layout(path):
    with gzip.open(path,'rb') as f:rows=pickle.load(f)
    worlds=sorted({k[-1] for k in rows})
    flags=np.ones((2,2,2,3),bool);coverage=np.zeros((2,2,2,2,2),int)
    examples=[[],[]];available=np.zeros((2,3),int)
    for a,q,t,s in np.ndindex(2,2,2,2):
        first=[rows[a,q,t,s,0,w] for w in worlds];target,valid=start_prior(first)
        physical=np.stack([r['tr'] for r in first]);frequency=(physical[:,:,None]==physical[:,None,:]).mean(0)
        if a==t==0:
            x=features(first[0]);examples[s].append((x[valid],target[valid].astype('f')))
            available[s]+=[(valid&target).sum(),(valid&~target).sum(),len(valid)]
        for d,w in np.ndindex(2,len(worlds)):
            row=rows[a,q,t,s,d,w];edges=row['logits'][1]>0
            allowed,eligible=(target,valid) if d==0 else end_prior(row,frequency)
            coverage[a,s,q,d]+=[eligible.sum(),len(eligible)]
            tree=forest(row['n'],row['pair'],np.argsort(row['x'][:,0],kind='stable'))
            for j,v in enumerate((edges,edges&tree,edges&(~eligible|allowed))):
                flags[a,s,q,j]&=correct(row,v)
    return flags,coverage,examples,available


def prepare(root):
    bank=root.parent/'repaint-split-ranking';upload=root/'upload';upload.mkdir(exist_ok=True)
    ok=True;out={};digest={};gaps=[];target_layouts=[];totals=[]
    for panel in (509,511):
        paths=sorted((bank/str(panel)).glob('*.pkl.gz'));assert len(paths)==96
        with ProcessPoolExecutor(8) as pool:data=list(pool.map(layout,paths))
        flags=np.stack([v[0] for v in data]);score=flags.sum(0);coverage=np.sum([v[1] for v in data],axis=0)
        counts=np.stack([v[3] for v in data]);counts_sum=counts.sum(0)
        with np.load(bank/f'{panel}-layouts.npz') as prev:
            np.testing.assert_array_equal(flags[...,0],prev['flags'][...,1,:].all(-1))
        old=json.loads((bank/f'links-{panel}.json').read_text())
        np.testing.assert_array_equal(score[...,1],np.array(old['complete'])[...,1])
        target_layouts.append((counts[...,:2]>0).sum(0));totals.append(counts_sum[:,:2])
        gaps.append(score[0,:,1,2]-score[0,:,1,1]);diff=score[...,2]-score[...,0]
        ok &= bool((counts_sum[:,:2].sum(1)/counts_sum[:,2]>=.90).all() and (score[...,2]>=72).all()
                   and (diff[1]>=-2).all() and (diff[0,:,1]>=6).all())
        out[panel]=dict(complete=score.tolist(),coverage=coverage.tolist(),training_counts=counts_sum.tolist(),
                        class_layouts=target_layouts[-1].tolist())
        for s in (0,1):
            slots=[]
            for path,row in zip(paths,data,strict=True):
                x,y=map(np.concatenate,zip(*row[2][s]))
                if not len(y):continue
                shuffle=np.random.default_rng([int(path.name.split('.')[0]),s,602]).permutation(y)
                slots.append((x,y,shuffle))
            x,y,shuffled=map(np.concatenate,zip(*slots));n=np.array([len(v[1]) for v in slots])
            table=np.zeros((len(n),n.max()),int)
            for i,(start,k) in enumerate(zip(n.cumsum()-n,n)):table[i,:k]=np.arange(start,start+k)
            p=upload/f'{panel}-{s}.npz';np.savez_compressed(p,x=x,y=y,shuffled=shuffled,count=n,table=table)
            digest[p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
    ok &= bool((np.mean(gaps,axis=0)>=-4).all() and (np.sum(target_layouts,axis=0)>=40).all() and (np.sum(totals,axis=0)>=100).all())
    if ok:Path(__file__).with_name(LOCK).write_text(json.dumps(digest,indent=2)+'\n')
    (root/'quality.json').write_text(json.dumps(dict(qualifies=ok,banks=out,arms=['dense','spatial','filmed_neighborhood'],
                 count_columns=['retained','excluded','all']),indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('root',type=Path);prepare(parser.parse_args().root)
