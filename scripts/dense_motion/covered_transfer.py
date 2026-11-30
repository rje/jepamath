"""Test three already trained grouping readers in otherwise identical covered histories."""
import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path
import numpy as np
import torch
from dense_motion.covered_assemblies import stock,load,Reject,visible_tracks,read_visits,BindingModel,model
from dense_motion.covered_memory_score import score,draws,describe

ARMS=('start','reference','mixed')


def run(root,c,matched=False):
    home=root.parent;camera=home/'camera-exposure'
    banks={a:[] for a in ARMS};det=[load(home/'near-pair-fit',s,'near') for s in (0,1)]
    for arm in ARMS:
        (root/arm).mkdir(exist_ok=True)
        for s in (0,1):
            args=dict(map_location='cpu',weights_only=True)
            if arm=='start':
                w={k:torch.load(camera/'start'/f'{s}-{k}.pt',**args) for k in ('motion','appearance')}
            else:w=torch.load(camera/'results'/f'{s}-{arm}.pt',**args)
            mot=BindingModel('raw').eval();app=model().eval()
            mot.load_state_dict(w['motion']);app.load_state_dict(w['appearance']);banks[arm].append((mot,app))
    data={a:[] for a in ARMS};ids=[];bad=Counter()
    for rank in range(16):
        for at in range(2000):
            ident=(433000000 if matched else 432000000)+200000*c+rank*1000+(at//1000)*70000+at%1000
            try:z=stock(ident,c,rank,matched_sites=matched);break
            except Reject as e:bad[str(e)]+=1
        else:raise RuntimeError((c,rank,bad))
        ids.append(ident);views=[visible_tracks(z,net) for net in det]
        if rank==0:np.savez_compressed(root/f'example-{c}.npz',movies=z['movies'],closed=z['closed'])
        for arm in ARMS:data[arm].append([read_visits(z,*views[s],*banks[arm][s]) for s in (0,1)])
    for arm,d in data.items():
        np.savez_compressed(root/arm/f'cell-{c}.npz',ids=ids,counts=[[v[0] for v in x] for x in d],
                            locations=[[v[1] for v in x] for x in d],native=[[v[2] for v in x] for x in d])
    (root/f'render-{c}.json').write_text(json.dumps(dict(ids=ids,rejected=bad))+'\n')


def compare(root):
    for arm in ARMS:score(root/arm,432,root.parent)
    byarm={a:np.load(root/a/'layouts.npz') for a in ARMS}
    rd=draws(4,8,432633);out={}
    for a in ('reference','mixed'):
        np.testing.assert_array_equal(byarm[a]['ids'],byarm['start']['ids'])
        gates=json.loads((root/a/'summary.json').read_text())['gates']
        v=out[a]=dict(absolute=sum(gates.values()),large_gains={},small_retention={},visit_accuracy={})
        for s,q in product((0,1),repeat=2):
            diffs=[]
            for k in (1,2,3):
                name=f'{q}_{s}_{k}_learned';truth=[k+1,k+2]
                def hits(arm):
                    y=byarm[arm][name].reshape(32,-1,2)
                    return abs(y-truth)<.5
                old,new=hits('start'),hits(a)
                diffs.append((new.astype(float)-old).mean((1,2)))
                if not q:v['small_retention'][f'{s}_{k}']=describe(new.all(2).mean(1)-old.all(2).mean(1),rd)
            if q:v['large_gains'][str(s)]=describe(np.mean(diffs,axis=0),rd)
        v['passes']=bool(v['absolute']==12 and all(x[0]>=.05 and x[1]>0 for x in v['large_gains'].values())
                         and all(x[0]>=-.05 for x in v['small_retention'].values()))
    for a in ARMS:
        counts=np.concatenate([np.load(root/a/f'cell-{c}.npz')['counts'] for c in range(4)]).reshape(64,2,2,4)
        out.setdefault(a,{})['visit_accuracy']={f'{q}_{s}_{j}':describe((counts[q::2,s,j]==[1,2,2,3]).mean(1),rd)
                                              for s,q,j in product(range(2),repeat=3)}
    (root/'comparison.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--cell',type=int);p.add_argument('--matched',action='store_true')
    args=p.parse_args()
    if args.cell is None:compare(args.root)
    else:run(args.root,args.cell,args.matched)
