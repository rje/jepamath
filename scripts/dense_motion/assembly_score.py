"""Compare disjoint mergers against connected components using identical pair evidence."""
import argparse,json
from itertools import product
from pathlib import Path
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from dense_motion.direction_curriculum_score import candidates,greedy,variation,model,batch_scores,draws,describe
from dense_motion.binding_curves_fit import BindingModel,ARMS


def components(n,edges):
    owner=list(range(n))
    for a,b in edges:
        x,y=owner[a],owner[b]
        if x!=y:owner=[x if k==y else k for k in owner]
    return len(set(owner)),np.array(owner)


def models(home,s,long,partial=None,lesson=False,lesson_partial=None):
    result={}
    for a,path in [('combined',home/'direction-curriculum/results'/f'{s}-both_mixed.pt'),
                   ('earlier',home/'crowded-binding/results'/f'{s}-context_future.pt')]:
        net=model().eval();net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True));result[a]=net
    if long:
        for a in ARMS:
            path=(partial or home/'binding-curves/results')/f'{s}-{a}-100000.pt'
            if partial is not None and not path.exists():continue
            net=BindingModel(a).eval()
            net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
            result[a+'_long']=net
    if lesson or lesson_partial:
        from dense_motion.assembly_lesson_fit import LESSONS
        for arm in LESSONS:
            net=BindingModel('raw').eval()
            path=(lesson_partial or home/'assembly-lesson/results')/f'{s}-{arm}.pt'
            if lesson_partial is not None and not path.is_file():continue
            net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
            result[arm]=net
    return result


def test(root,long,partial=None,material=False,radius=12,retention=False,lesson=False,lesson_partial=None):
    home=next(d for d in root.resolve().parents if (d/'crowded-binding').is_dir())
    locked=json.loads((home/'approaching-caps/distance-lock.json').read_text())
    systems={};diagnostics={};archives={};gates={}
    for panel in (('assembly',) if material and not retention else ('assembly','crowded_close','crowded_distant')):
        rd=draws(4,16,418883 if panel=='assembly' else 410883)
        for s in (0,1):
            blocks=[];X=[];ids=[];teacher=[0,0,0];adjacent_coverage=[]
            for c in range(4):
                folder=root if panel=='assembly' else home/'crowded-binding/replay'
                z=np.load(folder/f'cell-{c}.npz')
                ids.extend(z['ids'])
                for rank in range(16):
                    for w,loose in enumerate(product((0,1),repeat=2)):
                        if panel=='assembly':
                            p=z[f'{s}_{rank}'][w];truth=z['physical'][rank,w]
                            labels=[0,loose[0],sum(loose)]
                            gone=z[f'gone_{s}_{rank}'][w]
                        else:
                            d=int(panel=='crowded_close')
                            p=z[f'{s}_{rank}'][0,d,w];truth=z['physical'][rank,d,w]
                            labels=[0,loose[0],2,2+loose[1]]
                        n,pairs,x=candidates(p,radius)
                        dist=cdist(p[0,:n],truth)
                        ai,bi=linear_sum_assignment(dist)
                        mapping={int(a):int(b) for a,b in zip(ai,bi,strict=True) if dist[a,b]<=4}
                        complete=n==len(mapping)==len(truth);oracle=[];depart=[]
                        if material and panel=='assembly':
                            observed={tuple(sorted((mapping[a],mapping[b]))) for a,b in pairs if a in mapping and b in mapping}
                            adjacent_coverage.append([int((j,j+1) in observed) for j in (0,1)])
                        for a,b in pairs:
                            known=a in mapping and b in mapping
                            same=bool(known and labels[mapping[a]]==labels[mapping[b]])
                            oracle.append(float(not same))
                            if panel=='assembly':
                                resolved=(gone[a].sum()==gone[b].sum()==1)
                                bound=resolved and bool(gone[a].argmax()==gone[b].argmax())
                                depart.append(float(not bound));teacher[0]+=1
                                if known and resolved:teacher[1]+=1;teacher[2]+=int(same==bound)
                        blocks.append((n,pairs,len(X),mapping,labels,complete,oracle,depart))
                        X.extend(x)
            assert len(set(ids))==64
            nets=models(home,s,long,partial,lesson,lesson_partial);X=np.array(X)
            scores={a:batch_scores(net,X) for a,net in nets.items()}
            if material:scores.update({a+'_static':batch_scores(net,X,still=True) for a,net in nets.items()})
            scores['distance']=variation(X)
            scores['physical']=np.concatenate([b[-2] for b in blocks])
            if panel=='assembly':scores['departures']=np.concatenate([b[-1] for b in blocks])
            diagnostics[f'{panel}_{s}_input']=dict(all_starts=describe(np.array([b[5] for b in blocks]).reshape(64,4).mean(1),rd),
                                                    candidate_labels=teacher)
            if material and panel=='assembly':
                adj=np.array(adjacent_coverage).reshape(64,4,2)
                diagnostics[f'{panel}_{s}_input']['adjacent_pairs_available']=describe(adj.mean((1,2)),rd)
                rigid=np.array([[1,1],[1,0],[0,1],[0,0]],bool)
                diagnostics[f'{panel}_{s}_input']['rigid_adjacencies_missing']=int((~adj.astype(bool)&rigid).sum())
            for name,values in scores.items():
                cut=locked[str(s)]['threshold'] if name=='distance' else .5
                records={key:[] for key in ('greedy','graph')};trace={key:[] for key in records}
                for n,pairs,off,mapping,labels,complete,oracle,depart in blocks:
                    edges=[(v,a,b) for v,(a,b) in zip(values[off:off+len(pairs)],pairs,strict=True)
                           if (v<=cut if name=='distance' else v<cut)]
                    for policy,chosen in [('greedy',greedy(edges)),('graph',[(a,b) for _,a,b in edges])]:
                        total,parts=components(n,chosen)
                        records[policy].append(total if complete or name!='physical' else np.nan)
                        wrong=any(labels[mapping[a]]!=labels[mapping[b]] for a,b in chosen if a in mapping and b in mapping)
                        missed=(not complete or any(parts[a]!=parts[b] for a in mapping for b in mapping if labels[mapping[a]]==labels[mapping[b]]))
                        trace[policy].append([wrong,missed])
                for policy,arr in records.items():
                    key=f'{panel}_{s}_{name}_{policy}';p=np.array(arr).reshape(64,4)
                    hit=p==np.array([1,2,2,3] if panel=='assembly' else [2,3,3,4])
                    v=systems[key]=dict(all_worlds=describe(hit.all(1),rd),direct=describe(hit.mean(1),rd),
                                        first_world=describe(hit[:,0],rd))
                    for i,j in [(0,1),(0,2),(1,3),(2,3)]:v[f'unit_{i}_{j}']=describe(p[:,j]-p[:,i]==1,rd)
                    q=np.array(trace[policy]).reshape(64,4,2)
                    diagnostics[key]=dict(false_bridge=describe(q[:,:,0].mean(1),rd),
                                          disconnected_or_unmapped=describe(q[:,:,1].mean(1),rd))
                    archives[key]=p
                    if panel=='assembly' and policy=='graph':
                        gates[key]=bool(v['all_worlds'][0]>=.75 and v['direct'][0]>=.85 and min(v[k][0] for k in v if k.startswith('unit_'))>=.75)
            archives[panel+'_ids']=ids
    tag='interim' if partial is not None else ('long' if long else 'initial')
    if lesson:tag='lesson'
    if lesson_partial:tag='lesson-interim'
    if retention:tag+=f'-radius-{radius:g}'
    np.savez_compressed(root/(tag+'-layouts.npz'),**archives)
    (root/(tag+'-results.json')).write_text(json.dumps(dict(systems=systems,diagnostics=diagnostics,gates=gates),indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--long',action='store_true')
    p.add_argument('--partial',type=Path);p.add_argument('--material',action='store_true')
    p.add_argument('--radius',type=float,default=12);p.add_argument('--retention',action='store_true')
    p.add_argument('--lesson',action='store_true');p.add_argument('--lesson-partial',type=Path)
    a=p.parse_args();test(a.root,a.long or a.partial is not None,a.partial,a.material,a.radius,a.retention,a.lesson,a.lesson_partial)
