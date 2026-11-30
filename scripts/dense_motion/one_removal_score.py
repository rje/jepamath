"""Evaluate frozen outcome forecasts and compare matched contexts against collapsed histories."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from dense_motion.one_removal_fit import ARMS,model,reverse,frames,read
from learned_contributions.evaluate import draws
from motion_grouping.analyze import describe


@torch.inference_mode()
def run(root,split='held'):
    rd=draws(4,16,399117)
    data={};gates={};archive={}
    for s in (0,1):
        ids,x,y,common=read(root/split,s)
        assert len(set(ids))==64 and np.all(ids//1000000==(399 if split=='held' else 400))
        assert np.array_equal(x[:,:,0],x[:,:,-1]) or not np.all(x[:,:,0,-1]==1)
        joint={}
        def record(key,p):
            p=p.reshape(64,2);archive[f'{s}_{key}']=p
            hit=abs(p-[0,1])<.5;joint[key]=hit.all(1)
            d=p[:,1]-p[:,0]
            data[f'{s}_{key}']={m:describe(v,rd) for m,v in [('joint',joint[key]),('empty',hit[:,0]),('one',hit[:,1]),('contrast',abs(d-1)<.5),('mean_difference',d),('mean_rigid',p[:,0]),('mean_loose',p[:,1])]}
        record('teacher',y)
        for arm in ARMS:
            net=model()
            net.load_state_dict(torch.load(root/'results'/f'{s}-{arm}.pt',weights_only=True,map_location='cpu'))
            net.eval()
            for mode,observations in [('full',x),('lockstep',common),('collapsed',np.repeat(x[:,:,:1],9,axis=2))]:
                v=frames(torch.tensor(observations.reshape(-1,9,5),dtype=torch.float32),arm)
                p=(net(v)+net(reverse(v))).numpy()*.5
                record(arm+'_'+mode,p)
            if arm=='history':
                flags=x.copy()
                flags[...,:4]=0
                v=torch.tensor(flags.reshape(-1,9,5),dtype=torch.float32)
                record('availability_only',(net(v)+net(reverse(v))).numpy()*.5)
                valid=(x[...,4]==1).all((1,2))
                swapped=x[valid].copy()
                order=np.array([2,3,0,1])
                for pair in swapped:
                    bodies=pair[...,:4].copy()
                    a,b=bodies[:,0]
                    align_swap=np.linalg.norm(a-b[order])<np.linalg.norm(a-b)
                    for j in (0,1):
                        delta=bodies[1-j]-bodies[1-j,:1]
                        pair[j,:,:4]=bodies[j,:1]+(delta[:,order] if align_swap else delta)
                if len(swapped):
                    v=torch.tensor(swapped.reshape(-1,9,5),dtype=torch.float32)
                    p=((net(v)+net(reverse(v))).numpy()*.5).reshape(-1,2)
                    data[f'{s}_replacement']=dict(complete_contexts=int(valid.sum()),total=len(valid),mean_difference=float((p[:,1]-p[:,0]).mean()))
        d=data[f'{s}_history_full']
        gates[f'{s}_absolute']=bool(d['joint'][0]>=.85 and d['contrast'][0]>=.85)
        for other in ('static','permuted'):
            delta=describe(joint['history_full'].astype(float)-joint[other+'_full'],rd)
            d['vs_'+other]=delta
            gates[f'{s}_vs_{other}']=bool(delta[0]>=.25 and (other!='static' or delta[1]>0))
    np.savez_compressed(root/f'{split}-predictions.npz',**archive)
    (root/('summary.json' if split=='held' else split+'-summary.json')).write_text(json.dumps(dict(systems=data,gates=gates,qualify=all(gates.values())),indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path)
    p.add_argument('--split',choices=('held','rotation','stationary'),default='held');a=p.parse_args();run(a.root,a.split)
