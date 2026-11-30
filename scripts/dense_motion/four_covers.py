"""Frozen four-place transfer, with event and image-set matched alternatives."""
from collections import Counter
from itertools import product
from pathlib import Path
import argparse
import json
import numpy as np
import torch
from dense_motion.three_covers import histories
from dense_motion.glimpse_update import schedule
from dense_motion.revisit_fit import features,predict
from learned_contributions.evaluate import draws
from motion_grouping.analyze import describe

STOCKS=list(product((1,2),repeat=4))


def make_histories(rows, anchor, place, time, revised):
    others=[i for i in range(4) if i!=place]
    seq=[]
    labels=[]
    assignments=[]
    for counts,assignment in rows:
        mapped=[2*others[i//2]+i%2 for i in counts]
        mapped.insert(time, 2*place+anchor-1)
        stocks=list(assignment)
        stocks.insert(place,anchor)
        seq.append(tuple(mapped))
        labels.append(sum(stocks))
        assignments.append(STOCKS.index(tuple(stocks)))
    seq=np.array(seq)
    labels=np.array(labels)
    assert np.all(labels.reshape(-1,2)==[4+anchor,5+anchor])
    assert np.array_equal(seq[::2]%2,seq[1::2]%2)
    assert Counter(map(tuple,seq[::2]//2))==Counter(map(tuple,seq[1::2]//2))
    if revised:
        assert np.array_equal(np.sort(seq[::2],axis=1),np.sort(seq[1::2],axis=1))
    return seq,labels,np.array(assignments)


def latest(v, xy):
    dist=np.linalg.norm(xy[:,:,None]-xy[:,None,:],axis=-1)
    # Suppress an observation only when there is a matching later observation.
    repeated=((dist<=12/32)&np.triu(np.ones((5,5),dtype=bool),1)).any(-1)
    return (v*~repeated).sum(-1)


@torch.inference_mode()
def run(root,weights=None,base=390):
    coeff=np.load(weights or root.parent/'revisit-gate/results/weights.npz')
    stable=[(tuple(2*j+n-1 for j,n in zip(sites,counts,strict=True)),ass) for counts,sites,_,ass in histories()]
    changes=[row for pair in schedule() for row in pair]
    data={}
    for c in range(4):
        with np.load(root/'four'/f'{c}.npz') as z:
            for k,v in z.items():
                data.setdefault(k,[]).extend(v)
    ids=data['ids']
    assert len(set(ids))==64 and min(ids)>=base*1000000 and max(ids)<(base+1)*1000000
    rd=draws(4,16,390307)
    means={}
    diagnostics={}
    gates={}
    for s in (0,1):
        diagnostics[str(s)]=dict(complete=describe(np.mean(data[f'complete{s}'],axis=1),rd),
            readout=describe((abs(np.array(data[f'visible{s}'])-np.tile([1,2],4))<.5).mean(1),rd))
        for task,rows in [('unchanged',stable),('revised',changes)]:
            for anchor in (1,2):
                cumulative={}
                for k in range(64):
                    rotations=[[],[]]
                    for offset in (0,1):
                        place=(k+2*offset)%4
                        time=(k//4+2*offset)%5
                        rotations[offset]=make_histories(rows,anchor,place,time,task=='revised')
                    idx,labels,future=[np.concatenate(col) for col in zip(*rotations,strict=True)]
                    values=np.asarray(data[f'visible{s}'][k])[idx]
                    xy=np.asarray(data['xy'][k])[idx]
                    inp=np.concatenate((values[:,:,None],xy),axis=-1)
                    feat=torch.from_numpy(features(inp))
                    clust_equal=np.linalg.norm(xy[:,:,None]-xy[:,None,:],axis=-1)<=12/32
                    true_equal=(idx[:,:,None]//2==idx[:,None,:]//2)
                    if not np.array_equal(clust_equal,true_equal):
                        diagnostics.setdefault('failed_association_layouts',[]).append(int(ids[k]))
                    preds={'lookup':latest(values,xy),'verified':latest(np.asarray(data[f'verified{s}'][k])[idx],xy),
                           'future':np.asarray(data[f'future{s}'][k])[future]}
                    verified_input=inp.copy()
                    verified_input[:,:,0]=np.asarray(data[f'verified{s}'][k])[idx]
                    preds['supplement-verified']=predict(torch.from_numpy(coeff[f'{s}_supplement']),torch.from_numpy(features(verified_input)),'learn').numpy()
                    for arm,mode in [('first','first'),('stationary','learn'),('supplement','learn'),('supplement','first'),('supplement','last')]:
                        name=arm if arm=='first' or mode=='learn' else arm+'-'+mode
                        preds[name]=predict(torch.from_numpy(coeff[f'{s}_{arm}']),feat,mode).numpy()
                    for name,pred in preds.items():
                        hit=(abs(pred-labels)<.5).reshape(-1,2)
                        delta=pred[1::2]-pred[::2]
                        cumulative.setdefault(name,[]).append([hit.mean(),hit.all(-1).mean(),(abs(delta-1)<.5).mean(),delta.mean(),pred[::2].mean(),pred[1::2].mean()])
                for name,a in cumulative.items():
                    target=f'{s}_{task}_{anchor}_{name}'
                    v=means[target]={key:describe(col,rd) for key,col in zip(('direct','joint','contrast','difference','lower','upper'),np.asarray(a).T,strict=True)}
                    if name=='supplement':
                        gates[target]=bool(v['direct'][0]>=.85 and v['joint'][0]>=.75 and v['contrast'][0]>=.75)
    out=dict(systems=means,diagnostics=diagnostics,max_native_difference=int(max(data['max_rgb_difference'])),gates=gates,qualify=all(gates.values()))
    (root/'summary.json').write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    run(p.parse_args().root)
