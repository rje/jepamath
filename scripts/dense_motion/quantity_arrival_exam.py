"""Evaluate the same recurrent stop decision on matched physical histories and card arithmetic."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import numpy as np
import torch

from dense_motion.quantity_arrival_fit import Reader
from dense_motion.quantity_arrival_twins import run as make_twins
from dense_motion.quantity_product_decks import layout
from dense_motion.quantity_product_transfer import addition,repeat
from dense_motion.quantity_stop_exam import QUESTIONS

PACING=((0,),(1,),(0,2,1))


def read(home,s,arm):
    net=Reader().eval();net.load_state_dict(torch.load(home/'quantity-arrival-memory/results'/f'{s}-{arm}.pt',weights_only=True,map_location='cpu'))
    return net


def stop_tables(net):
    result=[];streams=[]
    for pattern in PACING:
        pulse=[0];indices=[]
        for step in range(10):
            if step:pulse.extend([0]*pattern[(step-1)%len(pattern)])
            indices.append(len(pulse));pulse.append(1)
        x=np.zeros((11,len(pulse),2),dtype='f')
        x[:,:,0]=np.arange(11)[:,None]/5;x[:,:,1]=pulse
        decision=net(torch.tensor(x)).numpy()[:,indices]>=0
        result.append(np.where(decision.any(1),decision.argmax(1)+1,0))
        streams.append(dict(pulse=pulse,after_arrival=indices,decision=decision.astype(int).tolist()))
    return np.stack(result),streams


def physical(home,bank,models):
    make_twins(home,bank)
    folder=home/f'quantity-arrival-{bank}'
    with np.load(folder/'pulses.npz') as z:ids,stock,truth,card,admit=[z[k] for k in ('ids','counts','truth','requests','physical')]
    obs=np.diff(stock,axis=-1,prepend=0)>0
    # Same grounded request on both twin movies; evaluator uses the renderer's intended request.
    target=truth.cumsum(-1)>=np.array([3,4])[None,:,None,None]
    all_final=[];all_full=[];actual=[]
    for s in (0,1):
        x=np.empty((*obs[:,s].shape,2),dtype='f');x[...,0]=card[:,s,:,None,None]/5;x[...,1]=obs[:,s]
        methods=[];histories=[];raw=[]
        for m in range(3):
            inputs=x.copy()
            if m==2:inputs[...,1]=0
            n=models[s][1 if m==1 else 0]
            pred=(n(torch.tensor(inputs.reshape(-1,12,2))).numpy()>=0).reshape(target.shape)
            valid=admit&(card[:,s]>0)
            methods.append((pred[...,-1]==target[...,-1]).all(2)&valid)
            histories.append((pred==target).all((-1,-2))&valid)
            raw.append(pred)
        all_final.append(np.stack(methods,-1));all_full.append(np.stack(histories,-1));actual.append(raw)
    h=np.array(all_final);v=h.mean(1);p=h.reshape(2,4,6,2,3).mean(2)
    passed=bool(v[:,:,0].min()>=.75 and p[:,[1,3],:,0].min()>=.75 and (v[:,:,0]-v[:,:,1:].max(-1)).min()>=.25)
    result=dict(qualified=passed,methods=['observed','shuffled','timer only'],totals=[6,8],joint_final=v.tolist(),
                joint_all_frames=np.array(all_full).mean(1).tolist(),by_palette=p.tolist(),layouts=ids.tolist())
    np.savez_compressed(folder/'behavior.npz',choice=actual,target=target,joint=h,ids=ids)
    (folder/'behavior.json').write_text(json.dumps(result,indent=2)+'\n');return result


def symbolic(home,bank,models):
    folder=home/f'quantity-product-{bank}'
    if bank==844:
        with np.load(folder/'scores.npz') as z:ids,lib,labels,splits=[z[k] for k in ('ids','library','labels','splits')]
    else:
        folder.mkdir(exist_ok=True)
        with ProcessPoolExecutor(4) as pool:rows=list(pool.map(layout,[(home,c,k,bank) for c in range(4) for k in range(6)]))
        ids,lib,labels,splits=map(np.array,zip(*rows))
    cells=ids%1000000//10000;q=np.array(QUESTIONS);targets=q.prod(1)
    with np.load(home/'quantity-binary-addition/results/binary.npz') as z:weights=z['weights']
    all_hits=[];all_pace=[];steps=[];raw=[]
    for s in (0,1):
        look=[stop_tables(model)[0] for model in models[s]];steps.append([table[:,1:].tolist() for table in look])
        w=weights[s,0]
        raw.append([[float(v) if table[a] else None for (a,b),v in zip(q,repeat(w,table[q[:,0]],q[:,1],False))] for table in look[0]])
        joint=[];by_pace=[]
        for i in range(len(ids)):
            parts=lib[i,s,np.arange(1,4),splits[i]-1];deck=addition(w,addition(w,parts[:,0],parts[:,1]),parts[:,2])
            j,k=np.where((cells[:,None]!=cells[None,:])&(cells[:,None]!=cells[i])&(cells[None,:]!=cells[i]))
            a,b=lib[j[:,None],s,0,q[:,0]-1],lib[k[:,None],s,0,q[:,1]-1];valid=(a>0)&(b>0)&np.all(parts>0)
            per=[]
            for n in range(len(PACING)):
                oa,sa=(table[n,np.maximum(a,0)] for table in look)
                y=np.stack((repeat(w,oa,b,False),repeat(w,sa,b,False),repeat(w,a,b,True),repeat(w,a,b,False)),axis=-1)
                d=abs(y[...,None]-deck);best=d==d.min(-1,keepdims=True)
                credit=(best*(labels[i]==targets[:,None])[None,:,None]).sum(-1)/best.sum(-1)
                credit*=valid[:,:,None];credit[:,:,0]*=oa>0;credit[:,:,1]*=sa>0;per.append(credit)
            joint.append(np.prod(per,axis=0).mean(0));by_pace.append(np.mean(per,axis=1))
        all_hits.append(joint);all_pace.append(by_pace)
    h=np.array(all_hits);v=h.mean(1);p=h.reshape(2,4,6,len(q),4).mean(2)
    qual=(v[:,:,0].min(0)>=.75)&(p[:,[1,3],:,0].min((0,1))>=.75)&((v[:,:,0]-v[:,:,1:3].max(-1)).min(0)>=.25)&(v[:,:,3].min(0)>=.75)&(p[:,[1,3],:,3].min((0,1))>=.75)
    d=dict(qualified=bool(qual[:9].all()),methods=['observed','shuffled','one addition','supplied repetition'],questions=QUESTIONS,
           joint=v.tolist(),by_palette=p.tolist(),by_schedule=np.array(all_pace).mean(1).tolist(),qualified_facts=qual.tolist(),
           stopping=steps,unrounded=raw,layouts=ids.tolist())
    np.savez_compressed(folder/'memory-scores.npz',hits=h,pace=all_pace,ids=ids,library=lib,labels=labels,splits=splits)
    (folder/'memory.json').write_text(json.dumps(d,indent=2)+'\n');return d


@torch.inference_mode()
def run(home):
    torch.set_num_threads(1)
    models=[[read(home,s,arm) for arm in ('observed','shuffled')] for s in (0,1)]
    for pb,sb in ((850,844),(852,854)):
        p=physical(home,pb,models);d=symbolic(home,sb,models)
        print(pb,p['qualified'],np.array(p['joint_final'])[:,:,0],sb,d['qualified'],np.array(d['joint'])[:,:,0],flush=True)
        if not (p['qualified'] and d['qualified']):break


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path);run(p.parse_args().home.resolve())
