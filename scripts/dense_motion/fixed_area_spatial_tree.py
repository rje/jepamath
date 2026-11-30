"""Test whether the observed starting geometry identifies a useful contact graph."""
import argparse,itertools,json
from pathlib import Path
import numpy as np
import torch

from dense_motion.constant_area_fit import PairReader
from dense_motion.two_weak_probes import components


def trees(n,pairs,lengths):
    viable=[]
    for idx in itertools.combinations(range(len(pairs)),n-1):
        if components(n,pairs[list(idx)])[0]==1:
            mask=np.zeros(len(pairs),bool);mask[list(idx)]=True;viable.append(mask)
    # Kruskal's ordered edges give the specified tie-break even with equal total weights.
    geo=np.zeros(len(pairs),bool)
    for k in np.argsort(lengths,kind='stable'):
        trial=geo.copy();trial[k]=True
        if components(n,pairs[trial])[0]<components(n,pairs[geo])[0]:geo=trial
    assert geo.sum()==n-1 and len(viable)==n**(n-2)
    return geo,np.stack(viable)


def matches(n,pairs,joins,truth):
    _,g=components(n,pairs[joins]);return np.array_equal(g[:,None]==g,truth[:,None]==truth)


@torch.inference_mode()
def assess(root,panel):
    ref=root.parent/'constant-area-learning';source=ref if panel!=536 else root
    heads=[]
    for s in (0,1):
        h=PairReader();h.load_state_dict(torch.load(ref/'results'/f'{s}-direction.pt',weights_only=True,map_location='cpu'));heads.append(h.eval())
    n=96 if panel in (509,511) else 64
    cells=np.zeros((n,2,4),float);mistakes=np.zeros((2,2,4),int)
    files=sorted((source/f'films-{panel}').glob('*.npz'))
    rejects=list((source/f'films-{panel}').glob('*.rejected'));assert len(files)+len(rejects)==n
    for j,p in enumerate(files):
        with np.load(p) as d:x,pairs,truth,y=[d[k] for k in ('x','pairs','ref','y')]
        np.testing.assert_array_equal(x[:,:,0],np.broadcast_to(x[0,:,0],x[:,:,0].shape))
        parts=truth.shape[1];geo,all_trees=trees(parts,pairs,x[0,:,0])
        oracle=all(matches(parts,pairs,a&geo,t) for a,t in zip(y,truth))
        for s,h in enumerate(heads):
            pred=h(torch.from_numpy(x)).numpy()>0
            def score(mask):return all(matches(parts,pairs,m&mask,t) for m,t in zip(pred,truth))
            cells[j,s]=[score(np.ones_like(geo)),score(geo),np.mean([score(mask) for mask in all_trees]),oracle]
            for i,mask in enumerate((~geo,geo)):
                guesses=pred[:,mask];labels=y[:,mask]
                mistakes[s,i]+=[(~labels).sum(),(guesses&~labels).sum(),labels.sum(),(~guesses&labels).sum()]
    if panel!=536:
        original=json.loads((ref/f'{panel}-score.json').read_text())
        for s in (0,1):assert int(cells[:,s,0].sum())==original['systems'][str(s)]['complete'][0]
    bs=np.random.default_rng(panel).integers(n,size=(10000,n));z={}
    for s in (0,1):
        v=cells[:,s];stats=dict(complete=v.sum(0).tolist(),gains=int(((v[:,1]==1)&(v[:,0]==0)).sum()),losses=int(((v[:,1]==0)&(v[:,0]==1)).sum()))
        for i,name in ((0,'all'),(2,'equal_budget')):
            diff=v[:,1]-v[:,i]
            stats['vs_'+name]=[float(diff.sum()),*np.quantile(diff[bs].sum(1),[.025,.975]).tolist()]
        z[s]=stats
    np.savez_compressed(root/f'{panel}-layouts.npz',cells=cells)
    result=dict(panel=panel,verified=len(files),order=['all','shortest_tree','mean_tree','physically_possible'],systems=z,
                error_rows=['off_tree','on_tree'],error_columns=['physical_splits','false_joins','physical_joins','false_splits'],errors=mistakes.tolist())
    if panel==536:
        result['qualifies']=bool(len(files)>=61 and all(v['complete'][1]>=48 and min(v['vs_all'][0],v['vs_equal_budget'][0])>=6 and min(v['vs_all'][1],v['vs_equal_budget'][1])>0 for v in z.values()))
    (root/f'{panel}.json').write_text(json.dumps(result,indent=2)+'\n')


def qualify(root):
    banks=[];gate=True
    for p in (509,511):
        with np.load(root/f'{p}-layouts.npz') as z:banks.append(z['cells'])
    summaries={}
    rng=np.random.default_rng(536);bs=rng.integers(96,size=(2,10000,96))
    for s in (0,1):
        diffs=[v[:,s,1]-v[:,s,0] for v in banks]
        gains=[float(d.sum()) for d in diffs];over_mean=np.mean([(v[:,s,1]-v[:,s,2]).sum() for v in banks])
        resample=(diffs[0][bs[0]].sum(1)+diffs[1][bs[1]].sum(1))/2
        ci=np.quantile(resample,[.025,.975]);oracle=[int(v[:,s,3].sum()) for v in banks]
        gate &= min(oracle)>=90 and min(gains)>=0 and np.mean(gains)>=6 and over_mean>=6 and ci[0]>0
        summaries[s]=dict(feasible=oracle,over_all=gains,mean_gain_ci=ci.tolist(),mean_over_equal_budget=float(over_mean))
    (root/'training-gate.json').write_text(json.dumps(dict(qualifies=bool(gate),systems=summaries),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--panel',type=int,choices=(509,511,534,536));a=p.parse_args()
    if a.panel is None:qualify(a.root)
    else:assess(a.root,a.panel)
