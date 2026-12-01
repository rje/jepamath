"""Describe frozen native predictions for true one-object refinements in a held bank."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
import torch
from dense_motion.localizing_a_split import predictions,metrics,METRICS
from dense_motion.native_forecast_groups import rows_for
from dense_motion.native_marker_recovery import readers
from dense_motion.one_object_difference import refinements


@torch.inference_mode()
def score(root):
    hw=root.parent;heads,cuts=readers(hw)
    changes=np.zeros((64,2,2,2,len(METRICS)))
    whole=np.zeros((64,2,2,2),bool)
    slices=defaultdict(list)
    verified=0
    for i in range(64):
        c,k=divmod(i,16);ident=564000000+c*200000+k*1000
        p=hw/'native-strong-rotation-564'/f'{ident}.pkl.gz'
        if not p.is_file():
            assert p.with_name(f'{ident}.rejected').is_file()
            continue
        rows=rows_for(p)
        if rows is None:continue
        verified+=1;whole[i]=True
        worlds=sorted({key[-1] for key in rows})
        truth=np.array([rows[0,0,0,0,w]['tr'] for w in worlds])
        num=np.array([len(set(v)) for v in truth])
        same=(truth[:,:,None]==truth[:,None,:]).astype(np.int8)
        ii,jj=np.array(refinements(truth)).T
        local=defaultdict(list)
        for s,q,t,d in np.ndindex(2,2,2,2):
            observed=[[],[]]
            for w in worlds:
                row=rows[s,q,t,d,w]
                np.testing.assert_array_equal(row['tr'],truth[w])
                score=heads[s](torch.from_numpy(row['single_forecast'][0])).numpy()
                for a,cut in enumerate((0.,cuts[s])):
                    pred=predictions(row,score>cut)
                    observed[a].append(pred);whole[i,s,q,a]&=pred[3]
                    local[s,q,a,int(num[w])].append([pred[0]==num[w],pred[3],pred[0]<num[w],pred[0]>num[w]])
            for a,obs in enumerate(observed):
                changes[i,s,q,a]+=metrics(obs,num,same,ii,jj)/4
        for key,table in local.items():slices[key].append(np.mean(table,axis=0))
    with np.load(hw/'native-strong-calibration/564-thresholds.npz') as baseline:
        for s in (0,1):
            for a,cut in enumerate((0.,cuts[s])):
                j,=np.flatnonzero(baseline['grid']==cut)
                np.testing.assert_array_equal(whole[:,s,:,a],baseline['complete'][:,s,:,j])
    idx=np.random.default_rng(564).integers(64,size=(10000,64))
    result={}
    for s,q,a in np.ndindex(2,2,2):
        vals=changes[:,s,q,a]
        low,high=np.quantile(vals[idx].mean(1),[.025,.975],axis=0)
        extra=vals[:,3]-vals[:,5]
        by_count={}
        for count in range(1,5):
            group=np.array(slices[s,q,a,count])
            if len(group):by_count[count]=dict(layouts=len(group),means=group.mean(0).tolist())
        result[f'{s}_{q}_{a}']=dict(mean=vals.mean(0).tolist(),lower=low.tolist(),upper=high.tolist(),
                                      localization_gain=[float(extra.mean()),*np.quantile(extra[idx].mean(1),[.025,.975]).tolist()],
                                      whole=int(whole[:,s,q,a].sum()),by_count=by_count)
    payload=dict(panel=564,verified=verified,cutoffs=cuts,metrics=METRICS,
                 count_metrics=['exact_count','exact_membership','too_few','too_many'],systems=result)
    (root/'564.json').write_text(json.dumps(payload,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();score(a.root)
