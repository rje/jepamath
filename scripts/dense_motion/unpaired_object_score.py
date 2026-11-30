"""Measure totals and the actual identity of the additional unpaired moving item."""
import argparse,json
from pathlib import Path
from itertools import product
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
import torch
from dense_motion.direction_curriculum_score import model,ARMS,batch_scores,candidates,greedy,variation,describe,draws


def run(root):
    home=root.parent
    ref=json.loads((home/'approaching-caps/distance-lock.json').read_text())
    records={};errors={};arrays={};out={};diag={};gates={};ids=[];near=[]
    for s in (0,1):
        nets={}
        for a in (*ARMS,'frozen'):
            path=(home/'crowded-binding/results'/f'{s}-context_future.pt' if a=='frozen' else
                  home/'direction-curriculum/results'/f'{s}-{a}.pt')
            net=model().eval();net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True));nets[a]=net
        for mode in ('absent','stationary','translating'):
            blocks=[];X=[]
            for c in range(4):
                z=np.load(root/f'cell-{c}.npz')
                if s==0 and mode=='absent':
                    ids.extend(z['ids']);near.extend(z['near'])
                for rank in range(16):
                    for i,clip in enumerate(z[f'{s}_{mode}_{rank}']):
                        n,pairs,features=candidates(clip);single=-1;complete=False
                        if mode!='absent':
                            physical=z['physical_'+mode][rank,i]
                            dist=cdist(clip[0,:n],physical)
                            a,b=linear_sum_assignment(dist)
                            mapped={j:k for k,j in zip(a,b,strict=True) if dist[k,j]<=4}
                            single=mapped.get(4,-1);complete=n==len(mapped)==5
                        blocks.append((n,pairs,len(X),single,complete));X.extend(features)
            X=np.array(X)
            score={a:batch_scores(net,X) for a,net in nets.items()}
            score['static']=batch_scores(nets['both_mixed'],X,True)
            score['distance']=variation(X)
            for a,v in score.items():
                cutoff=ref[str(s)]['threshold'] if a=='distance' else .5
                counts=[];trace=[]
                for n,pairs,offset,single,complete in blocks:
                    edges=[(p,j,k) for (j,k),p in zip(pairs,v[offset:offset+len(pairs)],strict=True)
                           if (p<=cutoff if a=='distance' else p<cutoff)]
                    picked=greedy(edges);counts.append(n-len(picked))
                    trace.append([single>=0,complete,any(single in e for e in picked)])
                key=f'{s}_{mode}_{a}'
                records[key]=np.array(counts).reshape(64,4)
                errors[key]=np.array(trace).reshape(64,4,3)
    assert len(set(ids))==64 and all(i//1000000==416 for i in ids)
    for label,mask in [('all',np.ones(64,bool)),('near',np.array(near)),('far',~np.array(near))]:
        # Original layout order is camera then rank; keep both balanced distance strata in the full bootstrap.
        if label=='all':
            order=np.concatenate([np.flatnonzero((np.arange(64)//16==c)&(np.array(near)==q)) for c,q in product(range(4),(True,False))]);rd=draws(8,8,416719)
        else:order=np.flatnonzero(mask);rd=draws(4,8,416719)
        for k,pred in records.items():
            s,mode,a=k.split('_',2)
            p=pred[order];truth=np.array([2,3,3,4])+int(mode!='absent')
            hit=p==truth;key=label+'_'+k
            v=out[key]=dict(direct=describe(hit.mean(1),rd),all_worlds=describe(hit.all(1),rd))
            unit=[]
            for j,jj in [(0,1),(0,2),(1,3),(2,3)]:
                m=v[f'unit_{j}_{jj}']=describe(p[:,jj]-p[:,j]==1,rd);unit.append(m[0])
            passed=hit.mean()>=.85 and hit.all(1).mean()>=.75 and min(unit)>=.75
            if mode!='absent':
                base=records[f'{s}_absent_{a}'][order]
                m=errors[k][order]
                diag[key]={key_:describe(m[:,:,j].mean(1),rd) for j,key_ in enumerate(('singleton_mapped','five_starts_mapped','singleton_merged'))}
                for w in range(4):
                    d=v[f'added_{w}']=describe(p[:,w]-base[:,w]==1,rd)
                    e=v[f'both_{w}']=describe(hit[:,w]&(base[:,w]==truth[w]-1),rd)
                    passed=passed and d[0]>=.85 and e[0]>=.85
            if a=='both_mixed':gates[key]=bool(passed)
    np.savez_compressed(root/'layouts.npz',ids=ids,near=near,**records,**{'diag_'+k:v for k,v in errors.items()})
    (root/'summary.json').write_text(json.dumps(dict(systems=out,diagnostics=diag,gates=gates),indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);run(p.parse_args().root)
