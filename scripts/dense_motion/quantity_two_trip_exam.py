"""Replay original bank choices and gates against the full visual-histogram forecast."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from dense_motion.quantity_two_trip_forecast import VisualForecast
from jepatrain.placement_eval import intervals
from two_trip_choices import choices
from sequence_learning.rules import summarize


def read(path):return json.loads(path.read_text())


def norm(d):
    shifted=d-d.min(axis=-1,keepdims=True)
    return shifted/np.maximum(shifted.max(axis=-1,keepdims=True),1e-10)


def score_banks(pred,banks):
    return abs(pred[:,:,None,None,:]-banks[:,None]).mean(-1).mean(-1)


@torch.inference_mode()
def evaluate(model,z):
    arrays=[]
    for window in ['visible','late','pre','still','first_only','second_only']:
        if window=='visible':
            pred=z['target']
        else:
            x=torch.tensor(z['x'],dtype=torch.float32)
            if window=='pre':x=x[:,:,np.arange(51)%4]
            elif window=='still':x=x[:,:,-1:].expand_as(x)
            elif window=='first_only':x[:,:,26:]=x[:,:,-1:].clone()
            elif window=='second_only':x[:,:,:26]=x[:,:,-1:].clone()
            initial=torch.tensor(z['initial'],dtype=torch.float32)
            pred=torch.cat([model(xs.flatten(0,1),start.repeat_interleave(4,0)).reshape(-1,4,64)
                            for xs,start in zip(x.split(24),initial.split(24))]).numpy()*32
        arrays.append((window,score_banks(pred,z['banks'])))
    return dict(arrays)


def analyze(ds,ids):
    rows=[dict(seed=seed,scores={k:v[i] for k,v in ds.items()}) for i,seed in enumerate(ids)]
    return summarize(rows,ids)


def calculate(study,archive):
    z=dict(np.load(study/'evaluation/test.npz'));ids=z['seed'].tolist()
    raw={};summary={};names=('four_way_final_count','first_balanced')
    for seed in (0,1):
        parent='plain'+str(seed)
        def records(folder):
            rows=sum([read(folder/f'{parent}-{j:03}.json')['rows'] for j in range(0,256,16)],[])
            assert [r['seed'] for r in rows]==ids
            return rows
        older=records(archive/'results')
        base={k:np.array([r['true'][k] for r in older]) for k in older[0]['true']}
        supplied=np.array([r['scores']['sum'] for r in records(archive/'results/comparators')])
        for arm,d in [('whole',base['late']),('sum',supplied)]:raw[arm+str(seed)]=d
        baseline=choices(base['late']);win=choices(supplied)
        arm_scores={}
        for arm in ('aligned','shuffled'):
            model=VisualForecast()
            chk=torch.load(study/'results'/f'{arm}{seed}.pt',weights_only=True,map_location='cpu')
            model.load_state_dict(chk['weights']);model.eval();ds=evaluate(model,z)
            for method,mats in [('rgb',ds),('combined',{k:(norm(v)+norm(base[k]))/2 for k,v in ds.items()})]:
                key=method+'_'+arm+str(seed);raw[key]=mats['late']
                metrics=analyze(mats,ids)
                counts=choices(mats['late']);arm_scores[key]=counts
                summary[key]=dict(gates=metrics['criteria'],passed_original=metrics['passed'],
                                  windows=metrics['windows'],ablations=metrics['full_minus_trip_removed'],
                                  starting_inventory=metrics['starting_inventory'],loss=chk['losses'],
                                  gains={k:intervals(counts['four_way_final_count']-v['four_way_final_count'])
                                         for k,v in [('whole',baseline),('sum',win)]})
        for method in ('rgb','combined'):
            k=method+'_aligned'+str(seed)
            ctrl=arm_scores[method+'_shuffled'+str(seed)]
            summary[k]['vs_shuffled']={n:intervals(arm_scores[k][n]-ctrl[n]) for n in names}
            summary[k]['passed']=bool(summary[k]['passed_original'] and
                                      all(v[1]>0 for v in [*summary[k]['gains'].values(),*summary[k]['vs_shuffled'].values()]))
    out=dict(summary=summary,passed=all(summary['combined_aligned'+str(i)]['passed'] for i in (0,1)),
             baselines={k:intervals(choices(raw[k])['four_way_final_count']) for k in ['whole0','whole1','sum0','sum1']})
    np.savez_compressed(study/'raw-scores.npz',ids=z['seed'],**raw)
    (study/'exam.json').write_text(json.dumps(out,indent=2)+'\n')
    print('qualified',out['passed'])
    for k,v in summary.items():
        print(k,v['windows']['late']['four_way_final_count'],v['gains']['sum'],v['gates'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('study',type=Path);p.add_argument('archive',type=Path)
    a=p.parse_args();torch.set_num_threads(4);calculate(a.study,a.archive)
