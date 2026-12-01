"""Apply the registered exact-count and area-opposition checks to full forecasts."""
import argparse
import json
from pathlib import Path

import numpy as np
from jepatrain.placement_eval import intervals
from dense_motion.quantity_uniform_delivery_exam import credits, stats, summarize
from dense_motion.quantity_witness_exam import METHODS

TRUTH=np.array([0,1,1,2])


def paired_success(d,opposed):
    probs=credits(d)
    joint=probs[:,0,3,2,None]*probs[:,2,1:3,1]
    valid=opposed.any(1)
    return ((joint*opposed).sum(1)[valid]/opposed.sum(1)[valid])


def run(study,previous):
    z=np.load(study/'detections.npz')
    rows=[r for r in json.loads((previous/'manifest.json').read_text()) if r['file'].startswith('development/')]
    old=np.load(previous/'raw-scores.npz')
    assert np.array_equal(z['ids'],[r['seed'] for r in rows]) and np.array_equal(old['ids'],z['ids'])
    phys=np.array([r['physics']['foreground_areas'] for r in rows]);area=(phys-phys[:,:,:1]).sum(-1)
    opposed=area[:,2,1:3]>area[:,0,3,None]
    assert opposed.sum()==64 and opposed.any(1).sum()==32
    n,lenpix=z['counts'],z['mass']
    endings,ending_area=z['endings'],z['areas']
    transit_scale,settled_scale=z['scales']
    def distances(f,e):
        return abs(f[:,:,:,:,None,None]-e[:,:,None,None,:,:]).mean(-1)
    localized=distances(n,endings)
    material=distances(lenpix/transit_scale,ending_area/settled_scale)
    result={};raw={}
    for seed in (0,1):
        methods={'paired':localized[:,seed],'shuffled':localized[:,seed+2],'area':material[:,seed],
                 'all_changed':localized[:,4],'whole':old['whole_'+str(seed)],'sum':old['sum_'+str(seed)],
                 'common_size':old['structured_'+str(seed)]}
        summary={key:stats(val) for key,val in methods.items()}
        paired={key:paired_success(val,opposed) for key,val in methods.items()}
        exact={key:summarize(val)['four_way_final_count'].mean(1) for key,val in methods.items()}
        diff={k:intervals(exact['paired']-exact[k]) for k in ('whole','sum','shuffled','all_changed','common_size','area')}
        versus_area=intervals(paired['paired']-paired['area'])
        checks={k:diff[k][1]>0 for k in ('whole','sum','shuffled')}
        for k in ('first_loaded','first_empty','second_loaded','second_empty'):
            checks[k]=summary['paired']['averaged'][k][1]>.6
        checks['count']=summary['paired']['averaged']['four_way_final_count'][1]>.5
        checks['both_opposed']=intervals(paired['paired'])[1]>.5
        checks['opposed_vs_area']=versus_area[1]>0
        f=n[:,seed];e=endings[:,seed]
        errors={}
        for count in range(3):
            active=TRUTH==count
            flight=f[:,:,active];end=e[:,active]
            errors[str(count)]={k:[float((v<count).mean()),float((v==count).mean()),float((v>count).mean())] for k,v in [('flight',flight),('ending',end)]}
        result[str(seed)]=dict(methods=summary,gains=diff,opposed={k:intervals(v) for k,v in paired.items()},
                               opposed_vs_area=versus_area,checks=checks,detector_errors=errors)
        for k,v in methods.items():raw[k+'_'+str(seed)]=v
        print(seed,{k:round(v.mean(),3) for k,v in exact.items()},'opposed',round(paired['paired'].mean(),3),checks)
    out=dict(passed=all(all(v['checks'].values()) for v in result.values()),seeds=result,training_area_scales=z['scales'].tolist())
    (study/'exam.json').write_text(json.dumps(out,indent=2)+'\n')
    np.savez_compressed(study/'raw-scores.npz',ids=z['ids'],**raw)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('study',type=Path);p.add_argument('previous',type=Path)
    a=p.parse_args();run(a.study,a.previous)
