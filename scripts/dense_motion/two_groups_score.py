"""Frozen extraction forecaster applied to candidate pairs among a whole tray's tracks."""
import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
import torch

from dense_motion.one_removal_fit import model,reverse
from dense_motion.two_groups import WORLDS
from dense_motion.rotation_fit import orient
from learned_contributions.evaluate import draws
from motion_grouping.analyze import describe


def tracks(frames):
    previous=frames[0][np.isfinite(frames[0]).all(-1)]
    path=[];seen=[]
    for f in frames[[0,1,2,3,4,3,2,1,0]]:
        current=f[np.isfinite(f).all(-1)]
        previous=previous.copy()
        valid=np.zeros(len(previous),bool)
        if len(current) and len(previous):
            old,new=linear_sum_assignment(cdist(previous,current))
            previous[old]=current[new]
            valid[old]=True
        seen.append(valid);path.append(previous)
    return np.stack(path),np.stack(seen)


def greedy(edges):
    used=set();selected=[]
    for _,a,b in sorted(edges):
        if a not in used and b not in used:
            selected.append((a,b))
            used.update((a,b))
    return selected


@torch.inference_mode()
def score_scene(frames,truth,nets,world):
    pts,vis=tracks(frames);start=pts[0];n=len(start)
    mapping={}
    if n:
        dist=cdist(start,truth)
        a,b=linear_sum_assignment(dist)
        mapping={int(i):int(j) for i,j in zip(a,b,strict=True) if dist[i,j]<=4}
    pairs=list(combinations(range(n),2))
    records={'native':n}
    edges={arm:[] for arm in ('near','static','plain','mixed','bearing','oracle')}
    if pairs:
        distances=[np.linalg.norm(start[a]-start[b]) for a,b in pairs]
        seq=[]
        for a,b in pairs:
            centered=(pts[:,[a,b]]-start[[a,b]].mean(0))/32
            seq.append(np.column_stack((centered.reshape(9,4),vis[:,a]&vis[:,b])))
        x=torch.from_numpy(np.array(seq)).float()
        for arm in ('near','static','plain','mixed','bearing','oracle'):
            if arm=='near':
                values=np.array(distances)
            else:
                v=x[:,:1].expand_as(x) if arm=='static' else x
                if arm=='bearing':v=torch.from_numpy(orient(v.numpy())).float()
                net=nets[arm if arm in ('plain','bearing') else 'mixed']
                values=((net(v)+net(reverse(v)))*.5).flatten().numpy()
            candidates=[]
            for (a,b),d,val in zip(pairs,distances,values,strict=True):
                if arm=='oracle':
                    if a not in mapping or b not in mapping or mapping[a]//2 != mapping[b]//2:continue
                elif d>12:continue
                if arm=='near' or val<.5:candidates.append((val,a,b))
            edges[arm]=greedy(candidates)
    complete=n==len(truth) and len(mapping)==len(truth)
    for arm,lst in edges.items():
        records[arm]=n-len(lst) if arm!='oracle' or complete else np.nan
    selected=edges['mixed']
    def physical(edge):
        a,b=edge
        return (mapping[a],mapping[b]) if a in mapping and b in mapping else (-1,-2)
    physical_edges=[physical(e) for e in selected]
    resolved={tuple(sorted(p)) for p in physical_edges}
    required={(2*j,2*j+1) for j in range(len(world)) if world[j]==0}
    false_cross=any(a>=0 and b>=0 and a//2!=b//2 for a,b in physical_edges)
    return records,np.array([complete,vis.all() and complete,required<=resolved,false_cross,
                             any(a<0 for a,b in physical_edges),len(required & resolved),
                             len(required),int(len(selected))]),selected


def run(root, base=406):
    home=next(d for d in root.resolve().parents if (d/"rotation-lesson").is_dir())
    nets={}
    for s in range(2):
        nets[s]={}
        for name, arm in [('mixed','raw_mixed'),('plain','raw_plain'),('bearing','bearing_mixed')]:
            m=model().eval()
            m.load_state_dict(torch.load(home/'rotation-lesson/results'/f'{s}-{arm}.pt',
                                         weights_only=True,map_location='cpu'))
            nets[s][name]=m
    ids=[];pred={};trace={}
    for c in range(4):
        z=np.load(root/f'cell-{c}.npz')
        for rank,i in enumerate(z['ids']):
            ids.append(i)
            for s in (0,1):
                p=z[f'{s}_{rank}'][0]
                for d,spacing in enumerate(('distant','close')):
                    values=[];checks=[]
                    for w,world in enumerate(WORLDS):
                        v,q,_=score_scene(p[d,w],z['physical'][rank,d,w],nets[s],world)
                        values.append(v);checks.append(q)
                    for name in values[0]:
                        pred.setdefault(f'{s}_{spacing}_{name}',[]).append([v[name] for v in values])
                    trace.setdefault(f'{s}_{spacing}',[]).append(checks)
    assert len(set(ids))==64 and np.all(np.array(ids)//1000000==base)
    rd=draws(4,16,base*1000+311)
    out={};diagnostics={};gates={}
    for key,raw in pred.items():
        p=np.array(raw);hit=p==[2,3,3,4]
        d=out[key]={'direct':describe(hit.mean(1),rd),'all_worlds':describe(hit.all(1),rd)}
        for j in range(4):d['world_'+str(j)]=describe(hit[:,j],rd)
        for i,j in [(0,1),(0,2),(1,3),(2,3)]:
            d[f'unit_{i}_{j}']=describe(p[:,j]-p[:,i]==1,rd)
        if key.endswith(('_mixed','_bearing')):
            gates[key]=bool(d['direct'][0]>=.85 and d['all_worlds'][0]>=.75
                            and all(v[0]>=.75 for k,v in d.items() if k.startswith('unit_')))
    for key,raw in trace.items():
        a=np.array(raw).astype(float)
        diagnostics[key]={n:describe(a[:,:,j].mean(1),rd) for j,n in enumerate(
                         ['four_mapped','uninterrupted_mapped','all_required_recovered','cross_merge',
                          'unmapped_merge','correct_rigid_edges','required_rigid_edges','merged_edges'])}
        diagnostics[key]['fraction_rigid_edges_recovered']=describe(a[:,:,5].sum(1)/a[:,:,6].sum(1),rd)
    np.savez_compressed(root/'layouts.npz',ids=ids,**pred,**trace)
    (root/'summary.json').write_text(json.dumps(dict(systems=out,diagnostics=diagnostics,
                                     gates=gates,qualify=all(gates.values())),indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('--base',default=406,type=int)
    a=parser.parse_args()
    run(a.root,a.base)
