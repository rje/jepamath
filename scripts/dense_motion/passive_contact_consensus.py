"""Share ordinary edge evidence across the two query ends of the same two films."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from dense_motion.localized_probes import read
from dense_motion.passive_contact_score import load_reader
from dense_motion.two_weak_probes import components
from dense_motion.connector_coat_data import label_graph


def pool(rows,logits):
    members={};out={k:v.copy() for k,v in logits.items()}
    disputed={k:np.zeros(len(v),bool) for k,v in logits.items()}
    support={k:np.zeros(len(v),bool) for k,v in logits.items()}
    for k,r in rows.items():
        pairs=np.sort(r['start'],axis=1);valid=(pairs[:,0]>=0)&(pairs[:,0]!=pairs[:,1])
        local={}
        for index in np.where(valid)[0]:local.setdefault(tuple(pairs[index]),[]).append(index)
        for pair,indices in local.items():
            if len(indices)==1:members.setdefault(pair,[]).append((k,indices[0]))
    for group in members.values():
        distinct={}
        for k,i in group:
            signature=rows[k]['x'][i].tobytes()
            # Equal feature rows can differ in the final floating-point bit across differently sized GEMMs.
            distinct.setdefault(signature,[]).append(float(logits[k][i]))
        if len(distinct)<2:continue
        votes=np.array([np.mean(sorted(vs),dtype=np.float64) for _,vs in sorted(distinct.items())])
        value=votes.mean();mixed=(votes.min()<=0<votes.max())
        for k,i in group:
            out[k][i]=value;disputed[k][i]=mixed;support[k][i]=True
    return out,disputed,support


@torch.inference_mode()
def assess(root,panel):
    source=root.parent/f'contact-passive-{panel}';wts=root.parent/'contact-passive-509/results'
    nets=[load_reader(wts/f'{s}-contact-8000.pt') for s in (0,1)]
    data={};stats={};verified=[];ids=[]
    for path in sorted(source.glob(f'{panel}*.pkl.gz')):
        ids.append(int(path.name.split('.')[0]));allrows=read(path)['rows'];layout={};ok=True
        for s,q in np.ndindex(2,2):
            for world in sorted({k[-1] for k in allrows}):
                rows={(t,d):allrows[s,q,t,d,world] for t,d in np.ndindex(2,2)}
                logits={k:nets[s](torch.from_numpy(r['x'])).numpy() for k,r in rows.items()}
                pooled,mixed,multi=pool(rows,logits)
                reverse=pool(dict(reversed(list(rows.items()))),logits)[0]
                for k,r in rows.items():
                    np.testing.assert_array_equal(pooled[k],reverse[k])
                    old=logits[k]>0;pred=pooled[k]>0
                    assert not ((old!=pred)&~multi[k]).any()
                    tr=r['tr'];ref=(tr>=0).all() and np.array_equal(tr,allrows[s,1-q,*k,world]['tr']);ok&=ref
                    truth=r['known'];correct=~r['target']
                    diag=np.where(mixed[k]&truth,correct,old)
                    key=f'{s}_{q}';a=stats.setdefault(key,np.zeros(8,int))
                    a+=np.array([len(old),multi[k].sum(),mixed[k].sum(),(pred!=old).sum(),(truth&(old!=correct)&(pred==correct)).sum(),
                                 (truth&(old==correct)&(pred!=correct)).sum(),(mixed[k]&truth).sum(),truth.sum()])
                    for name,j in (('original',old),('shared',pred),('witnessed',diag)):
                        right=ref and components(r['n'],r['pair'][j])[0]==len(set(tr))
                        good=right and label_graph(r['n'],r['pair'],j,r['anchor'],r['ov'],r['area'],tr)
                        layout.setdefault(key+'_'+name,[]).append([int(good),int(right),k[1]])
        for k,v in layout.items():
            a=np.array(v);data.setdefault(k,[]).append([a[:,0].all(),a[:,1].all(),a[:,0].mean(),a[a[:,2]==0,0].mean(),a[a[:,2]==1,0].mean()])
        verified.append(bool(ok))
    for path in sorted(source.glob(f'{panel}*.rejected')):
        ids.append(int(path.stem));verified.append(False)
        for a in data.values():a.append([0.]*5)
    assert len(ids)==len(set(ids))==64
    base=np.load(root.parent/'contact-passive-510/layouts.npz') if panel==510 else None
    boot=np.random.default_rng(panel).integers(64,size=(10000,64))
    out={};gates={}
    for s,q in np.ndindex(2,2):
        key=f'{s}_{q}';orig=np.array(data[key+'_original'])[:,0]
        if base is not None:
            np.testing.assert_array_equal(ids,base['ids']);np.testing.assert_array_equal(orig,base[key+'_contact'][:,0])
        for arm in ('original','shared','witnessed'):
            v=np.array(data[key+'_'+arm]);d=v[:,0]-orig
            out[key+'_'+arm]=dict(complete=int(v[:,0].sum()),count_only=int(v[:,1].sum()),per_world=float(v[:,2].mean()),
                forward=float(v[:,3].mean()),reverse=float(v[:,4].mean()),fixed=int((d>0).sum()),lost=int((d<0).sum()),
                gain=[float(d.mean()),*np.quantile(d[boot].mean(1),[.025,.975])])
    for s in (0,1):
        v=out[f'{s}_1_shared']['gain']
        gates[s]=bool(np.mean(verified)>=.95 and out[f'{s}_0_shared']['gain'][0]>=-2/64 and
                      v[0]>=(3 if panel==510 else 6)/64 and (panel==510 or v[1]>0))
    root.mkdir(exist_ok=True)
    (root/'final.json').write_text(json.dumps(dict(verified=sum(verified),systems=out,gates=gates,
         support={k:v.tolist() for k,v in stats.items()},fields=['pairs','multiple','disputed','changed','corrected','broken','verified_disputed','verified_pairs']),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--panel',type=int,choices=(510,513))
    a=p.parse_args();assess(a.root,a.panel)
