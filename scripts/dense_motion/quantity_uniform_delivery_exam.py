"""Apply frozen size-transfer comparisons with matched layout-level uncertainty."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from two_trip_choices import choices
from jepatrain.placement_eval import intervals
from dense_motion.quantity_two_trip_exam import norm,score_banks
from dense_motion.quantity_uniform_delivery_fit import DeliveryForecast

SIZES=('small','medium','large')
METRICS=('four_way_final_count','first_loaded','first_empty','second_loaded','second_empty','four_way_pattern')


def native(study,kind,seed,ids):
    parts=sorted((study/'results').glob(f'{kind}{seed}-*.json'))
    rows=[r for f in parts for r in json.loads(f.read_text())]
    assert [r['seed'] for r in rows]==ids.tolist()
    return {k:np.array([[s[k] for s in row['sizes']] for row in rows]) for k in rows[0]['sizes'][0]}


def summarize(distances):
    per_size=[choices(distances[:,size]) for size in range(3)]
    value={k:np.stack([s[k] for s in per_size],axis=1) for k in METRICS}
    return value


def credits(distances):
    near=np.abs(distances-distances.min(-1,keepdims=True))<=1e-12
    prob=near/near.sum(-1,keepdims=True)
    return np.stack([prob[...,0],prob[...,1:3].sum(-1),prob[...,3]],axis=-1)


def stats(d):
    s=summarize(d)
    class_probs=credits(d);truth=np.array([0,1,1,2])
    return dict(averaged={k:intervals(v.mean(1)) for k,v in s.items()},
                sizes={size:{k:intervals(v[:,j]) for k,v in s.items()} for j,size in enumerate(SIZES)},
                confusion={size:[class_probs[:,j,truth==c].mean(axis=(0,1)).tolist() for c in range(3)]
                           for j,size in enumerate(SIZES)},
                two_small=intervals(class_probs[:,0,3,2]),one_large=intervals(class_probs[:,2,1:3,1].mean(-1)))


@torch.inference_mode()
def predict(model,z,window):
    if window=='visible':return z['target']
    x=torch.as_tensor(z['x'],dtype=torch.float32)
    if window=='first_only':
        x[:,:,:,26:]=x[:,:,:,-1:].clone()
    elif window=='second_only':
        x[:,:,:,:26]=x[:,:,:,-1:].clone()
    elif window=='still':
        x=x[:,:,:,-1:].expand_as(x)
    elif window=='pre':
        x=x[:,:,:,np.arange(51)%4]
    elif window!='late':raise ValueError(window)
    initial=torch.tensor(z['initial'],dtype=torch.float32)
    preds=[model(a.flatten(0,2),b.repeat_interleave(12,0)).reshape(-1,3,4,64)
           for a,b in zip(x.split(8),initial.split(8))]
    return torch.cat(preds).numpy()*32


def run(study):
    z=dict(np.load(study/'evaluation.npz'))
    result={};raw={};passes=[]
    for i in (0,1):
        base=native(study,'whole',i,z['seed']);oracle=native(study,'sum',i,z['seed'])['sum']
        mats={'whole':base['late'],'sum':oracle}
        for arm in ('structured','direct','shuffled'):
            net=DeliveryForecast()
            net.load_state_dict(torch.load(study/'results'/f'{arm}{i}.pt',weights_only=True,map_location='cpu')['weights'])
            net.eval()
            for window in (base.keys() if arm=='structured' else ['late']):
                pred=predict(net,z,window)
                own=np.stack([score_banks(pred[:,j],z['banks']) for j in range(3)],axis=1)
                joint=(norm(own)+norm(base[window]))/2
                if window=='late':mats[arm]=joint;mats['rgb_'+arm]=own
                else:mats['structured_'+window]=joint
        summaries={k:stats(v) for k,v in mats.items()}
        cm=summarize(mats['structured'])
        gains={}
        for other in ('whole','sum','direct','shuffled'):
            sizes=[0,2] if other in ('direct','shuffled') else [0,1,2]
            delta=cm['four_way_final_count']-summarize(mats[other])['four_way_final_count']
            gains[other]=intervals(delta[:,sizes].mean(1))
        gates={k:v[1]>0 for k,v in gains.items()}
        for key in ('first_loaded','first_empty','second_loaded','second_empty'):
            gates[key]=summaries['structured']['averaged'][key][1]>.6
        gates['hidden_count']=summaries['structured']['averaged']['four_way_final_count'][1]>.5
        passes.append(all(gates.values()))
        result[str(i)]=dict(methods=summaries,gains=gains,gates=gates)
        for k,v in mats.items():raw[f'{k}_{i}']=v
        print(i,{k:round(summaries[k]['averaged']['four_way_final_count'][0],3)
                 for k in ('whole','sum','direct','shuffled','structured')},gates,flush=True)
    np.savez_compressed(study/'raw-scores.npz',ids=z['seed'],**raw)
    (study/'exam.json').write_text(json.dumps(dict(passed=all(passes),seeds=result),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('study',type=Path);a=p.parse_args()
    torch.set_num_threads(4);run(a.study)
