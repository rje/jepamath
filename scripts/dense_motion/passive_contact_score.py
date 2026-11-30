"""Score frozen passive readers at both query ends and turns on all new layouts."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from dense_motion.localized_probes import read
from dense_motion.passive_contact_fit import PassiveReader,ARMS
from dense_motion.connector_coat_data import label_graph
from dense_motion.two_weak_probes import components


@torch.inference_mode()
def assess(root,weights):
    models={}
    for s in (0,1):
        for arm in ARMS:
            models[s,arm]=load_reader(weights/f'{s}-{arm}-8000.pt')
    out,data,known,failures,iv=evaluate(root,models,ARMS,510,root)
    comparisons={};gates={}
    for s in (0,1):
        for q in (0,1):
            k=f'{s}_{q}';v=np.array(data[k+'_contact'])[:,0]
            comparisons[k]={a:iv(v-np.array(data[k+'_'+a])[:,0]) for a in ('lift','shuffled','native','fractional','appearance')}
        tray,prom=(comparisons[f'{s}_{q}'] for q in (0,1))
        gates[s]=dict(signal=bool(np.mean(known)>=.95 and prom['shuffled'][0]>=.10 and prom['shuffled'][1]>0),
            practical=bool(np.mean(known)>=.95 and prom['native'][0]>=.10 and prom['native'][1]>0 and tray['native'][0]>=-.05),
            absolute=bool(np.mean(known)>=.95 and min(out[f'{s}_{q}_contact']['complete'][0] for q in (0,1))>=.75))
    (root/'final.json').write_text(json.dumps(dict(layouts=64,verified=sum(known),failed=[p.stem for p in failures],systems=out,
                                                  differences=comparisons,gates=gates),indent=2)+'\n')

def load_reader(path):
    ck=torch.load(path,weights_only=True,map_location='cpu')
    model=PassiveReader(len(ck['center']))
    model.load_state_dict(ck)
    return model.eval()


@torch.inference_mode()
def evaluate(root,models,arms,panel,dest,*,input_features=None,expected_layouts=64):
    cuts=json.loads((root.parent/'localized-probes/locked.json').read_text())
    data={};pair_stats={};ids=[];sizes=[];known=[]
    for file in sorted(root.glob(f'{panel}*.pkl.gz')):
        ident=int(file.name.split('.')[0]);cell,rem=divmod(ident-panel*1000000,200000);rank=rem//1000
        ids.append(ident);sizes.append(3+(rank//4+cell)%2)
        rows=read(file)['rows'];obs={};verified=True
        for (s,q,t,d,w),r in rows.items():
            app=r['app']<.5;join={'appearance':app,'observed_lift':r['y']==0}
            x=torch.from_numpy(r['x'] if input_features is None else input_features(r))
            for arm in arms:
                join[arm]=models[s,arm](x).numpy()>0
            for arm in ('native','fractional'):
                one,valid,two,match=r[arm];low,high=cuts[arm][str(s)]
                join[arm]=app&~np.where(match,two>high,valid&(one>low))
            tr=r['tr'];reference_ok=(tr>=0).all() and np.array_equal(tr,rows[s,1-q,t,d,w]['tr'])
            verified&=reference_ok
            for name,edges in join.items():
                k=f'{s}_{q}_{name}';valid=r['known'];split=r['target']
                a=pair_stats.setdefault(k,np.zeros(4,int))
                a+=np.array([(valid&split).sum(),(valid&split&~edges).sum(),(valid&~split).sum(),(valid&~split&edges).sum()])
                count=components(r['n'],r['pair'][edges])[0];right=reference_ok and count==len(set(tr))
                complete=right and label_graph(r['n'],r['pair'],edges,r['anchor'],r['ov'],r['area'],tr)
                obs.setdefault(k,[]).append([t,d,int(complete),int(right)])
        known.append(bool(verified))
        for k,v in obs.items():
            a=np.array(v);ok=a[:,2];record=[ok.all(),a[:,3].all(),ok.mean(),a[:,3].mean(),
                                            *[ok[a[:,1]==i].mean() for i in (0,1)],
                                            *[ok[a[:,0]==i].all() for i in (0,1)]]
            data.setdefault(k,[]).append(record)
    failures=list(root.glob(f'{panel}*.rejected'))
    for file in sorted(failures):
        ident=int(file.stem);cell,rem=divmod(ident-panel*1000000,200000);rank=rem//1000
        ids.append(ident);sizes.append(3+(rank//4+cell)%2);known.append(False)
        for a in data.values():a.append([0.]*8)
    assert len(ids)==len(set(ids))==expected_layouts
    np.savez_compressed(dest/'layouts.npz',ids=ids,cap_count=sizes,verified=known,**{k:np.array(v) for k,v in data.items()})
    boot=np.random.default_rng(panel).integers(expected_layouts,size=(10000,expected_layouts))
    def iv(v):return [float(v.mean()),*np.quantile(v[boot].mean(1),[.025,.975]).tolist()]
    out={}
    for k,v in data.items():
        a=np.array(v);ps=pair_stats[k]
        out[k]=dict(complete=iv(a[:,0]),count_only=iv(a[:,1]),per_world=iv(a[:,2]),count_per_world=iv(a[:,3]),
            forward=iv(a[:,4]),reverse=iv(a[:,5]),turns=[iv(a[:,i]) for i in (6,7)],
            by_size={n:[int(a[np.array(sizes)==n,0].sum()),sizes.count(n)] for n in (3,4)},pair_counts=ps.tolist())
    return out,data,known,failures,iv


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('weights',type=Path)
    a=p.parse_args();assess(a.root,a.weights)
