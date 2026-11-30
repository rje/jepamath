"""Measure an observer that touches one still-unassigned region at a time."""
import argparse,gzip,json,pickle
from pathlib import Path
import numpy as np
from dense_motion.local_contact import components,label_graph


def explore(response,pix,cut):
    remaining=list(np.lexsort((pix[:,1],pix[:,0])));edges=[];actions=0
    while len(remaining)>1:
        i,*others=remaining
        row=response[i]>cut;actions+=1
        group=set(j for j in others if row[i] and row[j])
        edges.extend((min(i,j),max(i,j)) for j in group)
        remaining=[j for j in others if j not in group]
    return np.array(edges,dtype=int).reshape(-1,2),actions


def assess(root,panel):
    cuts=json.loads((root.parent/'contact-unscreened-507/first-cuts.json').read_text())
    total={};base=json.loads((root/'first-calibrated.json').read_text())
    for path in sorted(root.glob(f'{panel}*.pkl.gz')):
        ident=int(path.name.split('.')[0]);c=(ident-panel*1000000)//200000
        with gzip.open(path,'rb') as f:_,rows=pickle.load(f)
        obs={}
        for (s,q,w,sign),r in rows.items():
            edges,num=explore(r['response'],r['positions'],(cuts['held_camera'][c] if panel==507 else cuts['all'])[str(s)])
            tr=r['tr'];n=len(r['response'])
            count=components(n,edges)[0]==len(set(tr)) and (tr>=0).all()
            complete=count and label_graph(n,edges,np.ones(len(edges),bool),r['anchor'],r['ov'],r['area'],tr)
            obs.setdefault(f'{s}_{q}',[]).append([complete,count,num,n])
        for k,vs in obs.items():
            a=np.asarray(vs);total.setdefault(k,[]).append([a[:,0].all(),a[:,1].all(),a[:,0].mean(),a[:,2].sum(),a[:,3].sum(),len(a)])
    ref=np.load(root/'first-calibrated-layouts.npz');N=base['layouts']
    boot=np.random.default_rng(panel).integers(N,size=(10000,N));out={};gates={}
    for k,v in total.items():
        v.extend([[0.]*6 for _ in root.glob(f'{panel}*.rejected')]);a=np.array(v);assert len(a)==N
        d=a[:,0]-ref[k][:,0];save=1-a[:,3].sum()/a[:,4].sum()
        out[k]=dict(complete=int(a[:,0].sum()),count_only=int(a[:,1].sum()),per_world=a[:,2].mean(),actions=a[:,3].sum()/a[:,5].sum(),
            saving=save,delta=[d.mean(),*np.quantile(d[boot].mean(1),[.025,.975])])
        gates[k]=bool(d.sum()>=-N/32 and save>=.25)
    (root/'adaptive.json').write_text(json.dumps(dict(systems=out,gates=gates),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--panel',type=int)
    a=p.parse_args();assess(a.root,a.panel)
