"""Test frozen cargo forecasts under two fixed playback schedules of the same movies."""
from pathlib import Path
import argparse,json
import numpy as np
import torch
from dense_motion.quantity_cargo_episode_features import init,movie_features
from dense_motion.quantity_cargo_episode_score import read_panel,predict
from dense_motion.quantity_witness_inputs import changed
from dense_motion.quantity_witness_exam import runs
from dense_motion.quantity_witness_score import paired_success
from dense_motion.quantity_uniform_delivery_exam import summarize,stats
from jepatrain.placement_eval import intervals

SCHEDULES={'fast_first':[0,1,14,29,48,50], 'slow_first':[0,8,31,33,45,50]}
def run(study,weights,local):
    ordinary=json.loads((study/'exam.json').read_text())
    if not ordinary['passed']:raise ValueError('Independent ordinary result did not qualify')
    z,d,old,opposed=read_panel(study,study,study/'baseline')
    rows=json.loads((study/'manifest.json').read_text());init(local);torch.set_num_threads(1)
    original=np.load(study/'raw-scores.npz')
    schedules={key:np.rint(np.interp(np.arange(51),dst,[0,4,21,26,43,50])).astype(int) for key,dst in SCHEDULES.items()}
    visibility={k:[] for k in schedules};checksums={}
    for j,row in enumerate(rows):
        with np.load(study/row['file']) as rgb:
            q=rgb['queries'][:,:,:51];air=~(rgb['box'].repeat(8,0).repeat(8,1)|rgb['hopper'])
        for size in range(3):
            for h in range(4):
                v=(changed(q[size,h],q[size,0],12)&air).sum((-1,-2))>=2
                for key,ids in schedules.items():
                    n=len(runs(2*v[ids]));visibility[key].append(n==[0,1,1,2][h])
                    if j==0:
                        fresh=movie_features(q[size,h,ids],air)
                        stored=z['x'][j,:,size,h][:,ids]
                        error=float(np.max(abs(fresh-stored)))
                        checksums[key]=max(checksums.get(key,0),error)
                        if error>1e-5:raise ValueError('Retimed input features disagree with raw movies')
    result={};raw={'ids':z['seed']}
    for key,ids in schedules.items():
        output={}
        for i in (0,1):
            matrices={};empty={}
            for arm in ('paired','shuffled','clock'):
                prob,count=predict(weights,z['x'][:,:,:,:,ids,:],i,arm)
                raw[f'{key}_{arm}_prob{i}']=prob
                ds=abs(count[:,:,:,None,None]-d['endings'][:,i,None,None,:,:]).mean(-1)
                matrices[arm]=ds;raw[f'{key}_{arm}_{i}']=ds
                empty[arm]=intervals((count[:,:,0]>0).mean(1))
            metrics=stats(matrices['paired']);exact={k:summarize(v)['four_way_final_count'].mean(1) for k,v in matrices.items()}
            old_exact=summarize(original['paired_'+str(i)])['four_way_final_count'].mean(1)
            opposed_ci=intervals(paired_success(matrices['paired'],opposed))
            comparisons={k:intervals(exact['paired']-v) for k,v in [('shuffled',exact['shuffled']),('clock',exact['clock']),('ordinary',old_exact)]}
            gates={k:metrics['averaged'][k][1]>.6 for k in ('first_loaded','first_empty','second_loaded','second_empty')}
            gates.update(exact=metrics['averaged']['four_way_final_count'][1]>.7,opposed=opposed_ci[1]>.5,
                         clock=comparisons['clock'][1]>0,shuffled=comparisons['shuffled'][1]>0,retention=comparisons['ordinary'][1]>-.05)
            output[str(i)]=dict(metrics=metrics,opposed=opposed_ci,empty_false=empty['paired'],comparisons=comparisons,gates=gates)
        result[key]=dict(seeds=output,frames=ids.tolist(),visibility_correct=int(np.sum(visibility[key])),visibility_total=len(visibility[key]),replay_max_error=checksums[key])
    passed=all(all(seed['gates'].values()) for s in result.values() for seed in s['seeds'].values())
    (study/'tempo.json').write_text(json.dumps(dict(passed=passed,schedules=result),indent=2)+'\n')
    np.savez_compressed(study/'tempo-scores.npz',**raw)
    print('Playback transfer',passed,[[s['metrics']['averaged']['four_way_final_count'][0] for s in q['seeds'].values()] for q in result.values()])

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('study',type=Path);a.add_argument('weights',type=Path);a.add_argument('local',type=Path)
    p=a.parse_args();run(p.study,p.weights,p.local)
