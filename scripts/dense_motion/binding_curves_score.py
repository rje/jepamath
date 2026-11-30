"""Score preselected checkpoints on independent layouts and prior transfer panels."""
import argparse,json
from itertools import product
from pathlib import Path
import numpy as np
import torch
from scipy.stats import rankdata
from dense_motion.binding_curves_fit import BindingModel,ARMS,CHECKPOINTS
from dense_motion.direction_curriculum_score import read_clips,batch_scores,tally,model
from dense_motion.crowded_binding_fit import read
from dense_motion.rigid_distance import variation
from learned_contributions.evaluate import draws
from motion_grouping.analyze import describe


def metrics(pred,truth,rd,opposed):
    hit=pred==truth;d=dict(all_worlds=describe(hit.all(1),rd),direct=describe(hit.mean(1),rd))
    n=int(np.log2(len(truth)))
    for j,w in enumerate(product((0,1),repeat=n)):
        for bit in range(n):
            if w[bit]==0:
                i=j+2**(n-bit-1)
                d[f'unit_{j}_{i}']=describe(pred[:,i]-pred[:,j]==1,rd)
    if opposed:
        second=3 if n==2 else 6
        d['both_endpoints']=describe(hit[:,[0,second]].all(1),rd)
        d['plus_two']=describe(pred[:,second]-pred[:,0]==2,rd)
    return d


def training_scores(net,banks):
    result={};fresh_predictions=None
    for name,bank in banks.items():
        x=bank['x'];y=bank['y'];p=batch_scores(net,x)
        if name=='fresh':fresh_predictions=p
        subsets=({'replay':np.ones(len(y),bool)} if name=='replay' else {
                    f'{d}_{n}':(bank['key'][:,1]==d)&(bank['key'][:,2]==n) for d,n in product((0,1),(2,3))})
        for k,mask in subsets.items():
            valid=mask&np.isfinite(y);target=y[valid];q=p[valid]
            ranks=rankdata(q);pos=target==1;count=pos.sum()
            auc=(ranks[pos].sum()-count*(count+1)/2)/(count*(~pos).sum())
            result[k]=dict(auc=float(auc),bound_correct=float((q[~pos]<.5).mean()),
                           independent_correct=float((q[pos]>=.5).mean()))
    return result,fresh_predictions


def score(root):
    home=root.parent;out={};training={};checks={};gates={};archives={};effects={}
    ref=json.loads((home/'approaching-caps/distance-lock.json').read_text())
    previous=np.load(home/'crowded-binding/layouts.npz')
    for s in (0,1):
        panels={}
        for mode,n in product(('outward','inward','opposed'),(2,3)):
            panels[f'{mode}_{n}']=(n,0,417,*read_clips(root/'held'/mode,False,s,n,417))
        panels['retention_2']=(2,0,410,*read_clips(home/'crowded-binding/replay',True,s,2))
        for mode in ('absent','stationary','translating'):
            panels[mode+'_2']=(2,int(mode!='absent'),416,*read_clips(home/'unpaired-object',False,s,2,416,mode))
        banks={'fresh':read(home/'direction-curriculum/upload',s),'replay':read(home/'crowded-binding/upload',s)}
        old=model().eval();old.load_state_dict(torch.load(home/'direction-curriculum/results'/f'{s}-both_mixed.pt',map_location='cpu',weights_only=True))
        old_fresh=batch_scores(old,banks['fresh']['x'])
        for panel,(n,extra,base,ids,blocks,x) in panels.items():
            arrays_id_key='ids_'+str(base)
            if arrays_id_key in archives:np.testing.assert_array_equal(archives[arrays_id_key],ids)
            archives[arrays_id_key]=ids
            k=f'{s}_distance_{panel}'
            p=archives[k]=tally(variation(x),blocks,n,ref[str(s)]['threshold'],True)
            truth=n+extra+np.array(list(product((0,1),repeat=n))).sum(1)
            out[k]=metrics(p,truth,draws(4,16,base*1000+101),panel.startswith('opposed'))
        for arm,step in product(ARMS,CHECKPOINTS):
            k=f'{s}_{arm}_{step}';net=BindingModel(arm).eval()
            net.load_state_dict(torch.load(root/'results'/f'{s}-{arm}-{step}.pt',map_location='cpu',weights_only=True))
            training[k],fresh_preds=training_scores(net,banks)
            if arm=='raw' and step==2000:
                diff=abs(fresh_preds-old_fresh)
                checks[str(s)]=dict(max_prob_difference=float(diff.max()),mean_prob_difference=float(diff.mean()),
                                    identical_binary=float(((fresh_preds<.5)==(old_fresh<.5)).mean()))
            for panel,(n,extra,base,ids,blocks,x) in panels.items():
                prefix=k+'_'+panel
                rd=draws(4,16,base*1000+101);truth=n+extra+np.array(list(product((0,1),repeat=n))).sum(1)
                p=archives[prefix]=tally(batch_scores(net,x),blocks,n)
                v=out[prefix]=metrics(p,truth,rd,panel.startswith('opposed'))
                if step==100000 and base==417:
                    gates[prefix]=v['all_worlds'][0]>=.75 and v['direct'][0]>=.85 and min(a[0] for m,a in v.items() if m.startswith('unit_'))>=.75
                    if panel.startswith('opposed'):
                        gates[prefix+'_compensating']=v['both_endpoints'][0]>=.85 and v['plus_two'][0]>=.85
                if panel=='retention_2' and step==100000:
                    before=(previous[f'new_{s}_close_context_future']==truth).all(1)
                    effect=effects[prefix+'_minus_previous']=describe((p==truth).all(1).astype(float)-before,rd)
                    gates[prefix+'_retention']=effect[0]>=-.05
                if panel in ('stationary_2','translating_2'):
                    original=archives[k+'_absent_2'];delta=p-original
                    v['added_one']=describe((delta==1).mean(1),rd)
                    v['both_totals']=describe(((original==truth-1)&(p==truth)).mean(1),rd)
        for panel,(n,extra,base,*_) in panels.items():
            truth=n+extra+np.array(list(product((0,1),repeat=n))).sum(1)
            rd=draws(4,16,base*1000+101)
            for a,b in [('raw_100000','raw_2000'),('magnitude_100000','raw_100000'),('magnitude_100000','signed_100000')]:
                i=(archives[f'{s}_{a}_{panel}']==truth).all(1)
                j=(archives[f'{s}_{b}_{panel}']==truth).all(1)
                effects[f'{s}_{panel}_{a}_minus_{b}']=describe(i.astype(float)-j,rd)
    np.savez_compressed(root/'layouts.npz',**archives)
    (root/'summary.json').write_text(json.dumps(dict(systems=out,training=training,reproduction=checks,effects=effects,gates=gates),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);score(p.parse_args().root)
