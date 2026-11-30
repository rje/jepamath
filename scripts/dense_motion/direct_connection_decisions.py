"""Use held two-cap lift witnesses to trace which graph edges change under local-target practice."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from dense_motion.connector_coat_data import label_graph
from dense_motion.connector_coat_score import bounds,scores
from dense_motion.appearance_lesson_fit import model


def run(root,s):
    nets={}
    for arm in ('colift','direct'):
        net=model().eval()
        net.load_state_dict(torch.load(root.parent/'direct-connection-489/results'/f'{s}-{arm}-8000.pt',weights_only=True,map_location='cpu'))
        nets[arm]=net
    results={};cloud={}
    for file in sorted(root.glob('490*.npz')):
        with np.load(file) as z:
            for q in (0,1):
                pre=f'{s}_{q}_'
                keys=sorted(k[:-4] for k in z.files if k.startswith(pre) and k.endswith('_rgb'))
                rows=[{k:z[key+'_'+k] for k in ('rgb','pair','avail','truth','anchor','ov','area')} for key in keys]
                witnesses=set()
                for r in rows:
                    tr=r['truth'];labs,sizes=np.unique(tr,return_counts=True)
                    if (tr>=0).all() and sorted(sizes)==[1]*(len(tr)-2)+[2]:
                        witnesses.add(tuple(np.where(tr==labs[sizes==2][0])[0]))
                n=len(rows[0]['truth']);ok=len(witnesses)==n-1
                raw=np.concatenate([r['rgb'] for r in rows]);av=np.concatenate([r['avail'] for r in rows])
                votes={}
                for name,net in nets.items():
                    p=np.zeros(av.shape)
                    if av.any():p[av]=np.clip(scores(net,raw[av],'full'),1/(1+np.exp(12)),1/(1+np.exp(-12)))
                    votes[name]=p.sum(1)/av.sum(1)<.5
                hit={};per_class={};offset=0
                for r in rows:
                    ids=[np.where(r['anchor']==i)[0] for i in range(len(r['ov']))]
                    region_to_cap=np.array([v[0] if len(v)==1 and r['ov'][i,v[0]]>=.5*r['area'][v[0]] else -1 for i,v in enumerate(ids)],int)
                    ends=region_to_cap[r['pair']]
                    classes=np.full(len(ends),'unknown',dtype='<U24')
                    for j,(u,v) in enumerate(ends):
                        if not ok or min(u,v)<0 or u==v or np.any(r['truth'][[u,v]]<0):continue
                        adjacent=tuple(sorted((u,v))) in witnesses
                        same=r['truth'][u]==r['truth'][v]
                        classes[j]=('neighbor' if adjacent else 'indirect')+('_together' if same else '_apart')
                    end=offset+len(ends);a,b=[votes[k][offset:end] for k in ('colift','direct')];offset=end
                    for cl in ('neighbor_together','neighbor_apart','indirect_together','indirect_apart','unknown'):
                        sel=classes==cl
                        count=per_class.setdefault(cl,np.zeros(3,int))
                        count+=[sel.sum(),(a&sel).sum(),(b&sel).sum()]
                    cases={'colift':a,'direct':b}
                    for kind in ('neighbor','indirect','unknown'):
                        use=np.char.startswith(classes,kind)
                        cases['change_'+kind]=np.where(use,b,a)
                    for name,v in cases.items():
                        hit.setdefault(name,[]).append(label_graph(len(ids),r['pair'],v,r['anchor'],r['ov'],r['area'],r['truth']))
                for name,v in hit.items():results.setdefault(f'{q}_{name}',[]).append(float(all(v)))
                for cl,val in per_class.items():cloud.setdefault(f'{q}_{cl}',[]).append(val)
    rd=np.random.default_rng(490876).integers(64,size=(10000,64));hist={}
    for key,vals in cloud.items():
        a=np.array(vals);valid=a[:,0]>0
        hist[key]=dict(pairs=int(a[:,0].sum()),contributing_layouts=int(valid.sum()),
                       join_rates=(a[valid,1:]/a[valid,:1]).mean(0).tolist() if valid.any() else [])
    out=dict(complete={k:bounds(np.array(v),rd) for k,v in results.items()},categories=hist)
    prior=json.loads((root/f'final-{s}.json').read_text())['systems']
    for q in (0,1):
        for arm in nets:assert prior[f'{q}_{arm}_pooled'][0]==out['complete'][f'{q}_{arm}'][0]
    (root/f'decisions-{s}.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('seed',type=int);a=p.parse_args();run(a.root,a.seed)
