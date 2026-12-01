"""Trace count range, signed mistakes and one-group splits of the frozen native reader."""
import argparse,json
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from dense_motion.constant_area_fit import PairReader
from dense_motion.expected_motion_groups import ARMS
from dense_motion.localizing_a_split import predictions,metrics,METRICS
from dense_motion.native_forecast_groups import banks,rows_for
from dense_motion.one_object_difference import refinements


@torch.inference_mode()
def run(root,panel):
    source=root.parent/'native-forecast-groups'
    heads={}
    for s in (0,1):
        for name,_,_ in ARMS:
            net=PairReader();net.load_state_dict(torch.load(source/'results'/f'{s}-{name}.pt',weights_only=True,map_location='cpu'));heads[s,name]=net.eval()
    n=64 if panel==550 else 96
    full=np.zeros((n,2,2,3),bool);splits=np.zeros((n,2,2,3,len(METRICS)));slices=defaultdict(list)
    verified=0
    for i in range(n):
        c,k=divmod(i,n//4);f=banks(root,panel)/f'{panel*1000000+c*200000+k*1000}.pkl.gz'
        if not f.is_file():
            assert f.with_name(f'{f.name.split(".")[0]}.rejected').is_file();continue
        rows=rows_for(f)
        if rows is None:continue
        verified+=1;worlds=sorted({key[-1] for key in rows})
        truth=np.stack([rows[0,0,0,0,w]['tr'] for w in worlds]);target=np.array([len(set(y)) for y in truth])
        same=(truth[:,:,None]==truth[:,None,:]).astype(np.int8)
        ii,jj=np.array(refinements(truth)).T
        whole=np.ones((2,2,3),bool);one=defaultdict(list)
        for s,q,t,d in np.ndindex(2,2,2,2):
            preds=[[] for _ in ARMS]
            for w in worlds:
                row=rows[s,q,t,d,w];np.testing.assert_array_equal(row['tr'],truth[w]);x,late=row['single_forecast']
                for a,(name,_,_) in enumerate(ARMS):
                    logits=heads[s,name](torch.from_numpy(late if name=='late' else x)).numpy()
                    obs=predictions(row,logits>0);preds[a].append(obs);whole[s,q,a]&=obs[3]
                    num=target[w]
                    one[s,q,a,num].append([obs[0]==num,obs[3],obs[0]<num,obs[0]>num])
            for a,obs in enumerate(preds):splits[i,s,q,a]+=metrics(obs,target,same,ii,jj)/4
        full[i]=whole
        for k,vals in one.items():slices[k].append(np.mean(vals,axis=0))
    with np.load(source/f'{panel}-layouts.npz') as d:np.testing.assert_array_equal(full,d['complete'])
    rng=np.random.default_rng(panel);idx=rng.integers(n,size=(10000,n))
    arms={}
    for s,q,a in np.ndindex(2,2,3):
        v=splits[:,s,q,a];diff=v[:,3]-v[:,5]
        detail={}
        for num in range(1,5):
            u=slices[s,q,a,num]
            detail[num]=dict(layouts=len(u),means=np.mean(u,0).tolist()) if u else dict(layouts=0,means=None)
        arms[f'{s}_{q}_{ARMS[a][0]}']=dict(count_slices=detail,change_means=v.mean(0).tolist(),
                                            exact_split_gain=[float(diff.mean()),*np.quantile(diff[idx].mean(1),[.025,.975]).tolist()])
    (root/f'{panel}.json').write_text(json.dumps(dict(verified=verified,layouts=n,count_metrics=['count_correct','membership_correct','too_few','too_many'],
                                  change_metrics=METRICS,systems=arms),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('panel',type=int,choices=(509,511,550));a=p.parse_args();run(a.root,a.panel)
