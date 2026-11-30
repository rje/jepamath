"""Localize group errors to witnessed joins, splits and contradictory native graph paths."""
import argparse,gzip,json,pickle
from pathlib import Path
import numpy as np
import torch
from dense_motion.motion_evidence_held import film,settings,coatings,components,load,model,window,locations,changed_masks
from dense_motion.connector_coat_data import label_graph
from dense_motion.cap_surface_flow import read


@torch.inference_mode()
def cache(root,c):
    home=root.parent;cuts=json.loads((home/'center-readout-481/thresholds.json').read_text())
    nets=[load(model(),home/'repaint-centers/results'/f'{s}-varied-2000.pt') for s in (0,1)]
    start={}
    for file in sorted((home/'motion-evidence-497').glob('497*.pkl.gz')):
        ident=int(file.name.split('.')[0])
        if (ident-497000000)//200000!=c:continue
        rank=(ident-497000000-c*200000)//1000
        n=3+(rank//4+c)%2;paint=settings(c+101,rank,n,True)
        for r,q in np.ndindex(2,2):
            z=film(ident,c,rank,n,paint,coatings(ident,c,rank,True)[q],regime=r)
            frames=z['movies'][:,[0,4]].reshape(-1,128,128,3);keep=window(z)
            for s,net in enumerate(nets):
                heat=net(torch.from_numpy(frames))[:,0].sigmoid().numpy()
                for i,(im,h) in enumerate(zip(frames,heat)):
                    masks=changed_masks(im,z['empty'],keep,locations(h,keep,'centroid',cuts[str(s)]['centroid']['threshold']))
                    start[ident,r,q,s,i%2,i//2]=np.array([np.argwhere(m).mean(0) for m in masks]).reshape(-1,2)
    with gzip.open(root/f'{c}.pkl.gz','wb') as f:pickle.dump(start,f,protocol=5)


def reversed_tracks(row,other,points,opoints):
    def absolute(rec,pts):
        pair,x=rec[6:8];a=32*x[:,:5,:2,:2]+pts[pair].mean(axis=1)[:,None,None]
        valid=(x[:,:5,:2,2]>0).all((1,2))
        return a,valid
    a,va=absolute(row,points);b,vb=absolute(other,opoints);out=np.full(len(a),-1,int)
    if len(a) and len(b):
        match=np.zeros((len(a),len(b)),bool)
        for stride in (1,-1):
            match|=(abs(a[:,None]-b[None,:,::-1,::stride])<.0001).all((2,3,4))
        match&=va[:,None]&vb
        match&=(match.sum(1)==1)[:,None]&(match.sum(0)==1)[None,:]
        ia,ib=np.where(match);out[ia]=ib
    return out


def score(root):
    home=root.parent;ref=home/'physical-motion-trace'
    obs={tuple(a[:6]):a[7:] for a in read(ref,497)};cut=json.loads((ref/'thresholds.json').read_text())
    starts={}
    for c in range(4):
        with gzip.open(root/f'{c}.pkl.gz','rb') as f:starts.update(pickle.load(f))
    layouts={};pairs={};strata={}
    for file in sorted((home/'motion-evidence-497').glob('497*.pkl.gz')):
        ident=int(file.name.split('.')[0]);c,rem=divmod(ident-497000000,200000);rank=rem//1000
        with gzip.open(file,'rb') as f:records={tuple(a[:5]):a for a in pickle.load(f) if a[0]!=2}
        per={}
        for key,row in records.items():
            r,q,s,d,w,k,pair,x,app,y,anchor,ov,area,tr=row
            v,ok,foot,good,_,_=obs[ident,*key];native=ok&(v>cut[f'{s}_0']['threshold'])
            for arm,veto in [('native',native),('footprint',np.where(good,foot>cut[f'{s}_1']['threshold'],native))]:
                joined=(app<.5)&~veto
                for name,join in [('base',joined),('cut_false_joins',joined&~(y==1)),('restore_false_splits',joined|(y==0)),('both',(joined&~(y==1))|(y==0))]:
                    count,g=components(k,pair[join])
                    hit=(tr>=0).all() and count==len(set(tr)) and label_graph(k,pair,join,anchor,ov,area,tr)
                    per.setdefault(f'{s}_{r}_{q}_{arm}_{name}',[]).append(hit)
                    if name=='base':
                        correct=veto & (y==1);indirect=(g[pair[:,0]]==g[pair[:,1]])
                        st=pairs.setdefault(f'{s}_{r}_{q}_{d}_{arm}',np.zeros(6,int))
                        st+=np.array([len(pair),correct.sum(),(correct&indirect).sum(),(joined&(y==1)).sum(),(~joined&(y==0)).sum(),(~np.isfinite(y)).sum()])
            alt=(r,q,s,1-d,w);m=reversed_tracks(row,records[alt],starts[ident,*key],starts[ident,*alt]);known=m>=0
            ov,ook,*_=obs[ident,*alt];altv=ook&(ov>cut[f'{s}_0']['threshold'])
            decisions=native.copy()
            if known.any():decisions[known]&=altv[m[known]]
            strength=(rank//3+c)%2
            st=strata.setdefault(f'{s}_{r}_{q}_{d}_{len(tr)}_{strength}',np.zeros(12,int))
            pos=y==1;neg=y==0
            st+=np.array([len(x),known.sum(),pos.sum(),neg.sum(),(pos&~native).sum(),(neg&native).sum(),(known&pos).sum(),(known&neg).sum(),
                (known&pos&~decisions).sum(),(known&neg&decisions).sum(),(known&(abs(v-ov[m.clip(min=0)])>1e-4)).sum() if len(ov) else 0,known.sum()-(known&ok).sum()])
        for key,values in per.items():layouts.setdefault(key,[]).append(all(values))
    totals={k:sum(v) for k,v in layouts.items()}
    transitions={}
    for s,r,q in np.ndindex(2,2,2):
        for arm in ('native','footprint'):
            pre=f'{s}_{r}_{q}_{arm}_'
            base,cut,restore,both=[np.array(layouts[pre+k]) for k in ('base','cut_false_joins','restore_false_splits','both')]
            transitions[pre[:-1]]=[int(x.sum()) for x in (~base&cut&~restore,~base&restore&~cut,~base&cut&restore,~base&~cut&~restore&both,~base&~cut&~restore&~both)]
    (root/'final.json').write_text(json.dumps(dict(layouts=totals,transitions=transitions,pairs={k:v.tolist() for k,v in pairs.items()},strata={k:v.tolist() for k,v in strata.items()},
        transition_fields=['cut_only','restore_only','either','both_required','unresolved'],pair_fields=['pairs','correct_motion_vetoes','reconnected','false_joins','false_splits','unwitnessed'],
        stratum_fields=['pairs','aligned','separate','same','missed','false_vetoes','aligned_separate','aligned_same','aligned_missed','aligned_false_vetoes','aligned_range_discrepancies','aligned_incomplete']),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--cell',type=int);a=p.parse_args()
    if a.cell is None:score(a.root)
    else:cache(a.root,a.cell)
