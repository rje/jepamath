"""Apply the frozen episode decision, unchanged ending reader and registered gates."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from dense_motion.quantity_cargo_episode_fit import ARMS,EpisodeReader,clock_features
from dense_motion.quantity_witness_score import paired_success
from dense_motion.quantity_witness_exam import runs
from dense_motion.quantity_uniform_delivery_exam import stats,summarize
from jepatrain.placement_eval import intervals

@torch.inference_mode()
def predict(weights,x,seed,arm):
    model=EpisodeReader().eval()
    model.load_state_dict(torch.load(weights/f'{arm}{seed}.pt',weights_only=True,map_location='cpu'))
    data=torch.as_tensor(x[:,seed],dtype=torch.float32)
    if arm=='clock':data=clock_features(data)
    prob=model(data.reshape(-1,51,13)).sigmoid().numpy().reshape(*data.shape[:-1])
    count=np.array([len(runs(2*(p>.5))) for p in prob.reshape(-1,51)]).reshape(prob.shape[:-1])
    return prob,count

def read_panel(study,source,witness):
    z=dict(np.load(study/'development.npz'));d=dict(np.load(witness/'detections.npz'))
    old=dict(np.load(witness/'raw-scores.npz'))
    rows=[r for r in json.loads((source/'manifest.json').read_text()) if r['file'].startswith('development/')]
    assert np.array_equal(z['seed'],d['ids']) and np.array_equal(z['seed'],old['ids'])
    assert np.array_equal(z['seed'],[r['seed'] for r in rows])
    area=np.array([r['physics']['foreground_areas'] for r in rows]);a=(area-area[:,:,:1]).sum(-1)
    opposed=a[:,2,1:3]>a[:,0,3,None]
    return z,d,old,opposed

def run(study,source,witness,weights):
    z,d,old,opposed=read_panel(study,source,witness)
    result={};raw={'ids':z['seed']};signals={'ids':z['seed']}
    for i in (0,1):
        methods={name:old[key+'_'+str(i)] for name,key in [('localized','paired'),('whole','whole'),('sum','sum'),('area','area')]}
        for arm in ARMS:
            prob,counts=predict(weights,z['x'],i,arm)
            methods[arm]=abs(counts[:,:,:,None,None]-d['endings'][:,i,None,None,:,:]).mean(-1)
            signals[arm+'_counts'+str(i)]=counts;signals[arm+'_prob'+str(i)]=prob
        meta={k:stats(v) for k,v in methods.items()}
        both={k:paired_success(v,opposed) for k,v in methods.items()}
        exact={k:summarize(v)['four_way_final_count'].mean(1) for k,v in methods.items()}
        gains={k:intervals(exact['paired']-v) for k,v in exact.items() if k!='paired'}
        checks={k:gains[k][1]>0 for k in ('localized','whole','sum','clock','shuffled')}
        for k in ('first_loaded','first_empty','second_loaded','second_empty'):
            checks[k]=meta['paired']['averaged'][k][1]>.60
        delta=intervals(both['paired']-both['area'])
        checks.update(exact=meta['paired']['averaged']['four_way_final_count'][1]>.7,
                      opposed=intervals(both['paired'])[1]>.5,opposed_vs_area=delta[1]>0,
                      overall_vs_area=gains['area'][1]>-.05)
        c=signals['paired_counts'+str(i)]
        result[str(i)]=dict(methods=meta,gains=gains,opposed={k:intervals(v) for k,v in both.items()},
                            opposed_vs_area=delta,checks=checks,empty_false=intervals((c[:,:,0]>0).mean(1)),
                            flight_exact=intervals((c==np.array([0,1,1,2])).mean((1,2))))
        for k,v in methods.items():raw[k+'_'+str(i)]=v
        print(i,{k:round(v.mean(),3) for k,v in exact.items()},'opposed',both['paired'].mean(),'empty_false',result[str(i)]['empty_false'],checks)
    np.savez_compressed(study/'raw-scores.npz',**raw);np.savez_compressed(study/'signals.npz',**signals)
    (study/'exam.json').write_text(json.dumps(dict(passed=all(all(s['checks'].values()) for s in result.values()),seeds=result,
                                            opposed_pairs=int(opposed.sum()),opposed_layouts=int(opposed.any(1).sum())),indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('study',type=Path);p.add_argument('source',type=Path);p.add_argument('witness',type=Path);p.add_argument('--weights',type=Path)
    a=p.parse_args();torch.set_num_threads(2);run(a.study,a.source,a.witness,a.weights or a.study/'results')
