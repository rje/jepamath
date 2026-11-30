"""Fit on size-selected regions and compare both frozen heads on the same 521M films."""
import argparse
import json
from pathlib import Path

import numpy as np

from dense_motion.learn_directional_motion import features, train


def compare(root):
    from dense_motion.passive_proposal_ceiling import outcome
    from dense_motion.localized_probes import read
    from dense_motion.passive_contact_score import evaluate,load_reader
    home=root.parent
    curriculum=json.loads((root/'upload/curriculum.json').read_text())
    secondary=all(v['qualifies'] for v in curriculum.values())
    names=('original','adapted','uncertain','matched') if secondary else ('original','adapted')
    nets={}
    for s in (0,1):
        for name in names:
            model=home/'directional-lesson-517/results' if name=='original' else root/'results'
            arm='mixed_vector' if name in ('original','adapted') else name
            nets[s,name]=load_reader(model/f'{s}-{arm}-8000.pt')
    stats,arrays={},{}
    for policy in ('native','selected'):
        source=home/f'marker-521-{policy}'
        dest=root/policy
        dest.mkdir(exist_ok=True)
        scores,data,known,failed,interval=evaluate(source,nets,names,521,dest,input_features=features)
        stats[policy]=dict(systems=scores,verified=sum(known),failed=[f.stem for f in failed])
        with np.load(dest/'layouts.npz') as z:
            order=np.argsort(z['ids'])
            current=z['ids'][order]
        if policy=='native':
            ids=current
        else:
            np.testing.assert_array_equal(current,ids)
        arrays[policy]={k:np.array(v)[order,0] for k,v in data.items()}
    possible=np.zeros((64,2,2,2),bool)  # layout, policy, seed, coating
    selected=np.zeros((64,2,2),bool)
    verified=np.zeros(64,bool)
    for j,ident in enumerate(ids):
        files=[home/f'marker-521-{p}'/f'{ident}.pkl.gz' for p in ('native','selected')]
        if not all(p.exists() for p in files):
            assert all(p.with_name(f'{ident}.rejected').exists() for p in files)
            continue
        a,b=map(read,files)
        assert a['starts']==b['starts'] and a['rows'].keys()==b['rows'].keys()
        verified[j]=True
        possible[j]=True
        for k,old in a['rows'].items():
            s,q=k[:2]
            new=b['rows'][k]
            np.testing.assert_array_equal(old['tr'],new['tr'])
            verified[j] &= (old['tr']>=0).all() and np.array_equal(old['tr'],a['rows'][s,1-q,*k[2:]]['tr'])
            selected[j,s,q]=b['scale_choices'][s,q][0]
            if not selected[j,s,q]:
                for key in ('x','direction','pair','anchor','ov','area','n'):
                    np.testing.assert_array_equal(old[key],new[key])
            for ix,row in enumerate((old,new)):
                if possible[j,ix,s,q]:
                    possible[j,ix,s,q]=(row['tr']>=0).all() and outcome(row)=='possible'
    cell,rem=np.divmod(ids-521000000,200000)
    large=(rem//2000+cell)%2
    comp={}
    n_verified=int(verified.sum())
    assert all(v['verified']==n_verified for v in stats.values())
    practical=absolute=n_verified>=61
    qualifies_secondary=secondary and n_verified>=61
    for s,q in np.ndindex(2,2):
        key=f'{s}_{q}'
        by={}
        for ix,p in enumerate(('native','selected')):
            old,new=[arrays[p][key+'_'+n] for n in ('original','adapted')]
            assert (np.maximum(old,new)<=possible[:,ix,s,q]).all()
            if ix:
                same=~selected[:,s,q]
                for n in names:
                    np.testing.assert_array_equal(arrays['native'][key+'_'+n][same],arrays['selected'][key+'_'+n][same])
            delta=interval(new-old)
            by[p]=dict(original=int(old.sum()),adapted=int(new.sum()),paired=delta,
                       gains=int(((new==1)&(old==0)).sum()),losses=int(((new==0)&(old==1)).sum()),
                       possible=int(possible[:,ix,s,q].sum()),by_size={str(i):[int(v[large==i].sum()) for v in (old,new,possible[:,ix,s,q])] for i in (0,1)})
            if secondary:
                chosen=arrays[p][key+'_uncertain']
                control=arrays[p][key+'_matched']
                assert (np.maximum(chosen,control)<=possible[:,ix,s,q]).all()
                dm,du=interval(chosen-control),interval(chosen-new)
                by[p].update(uncertain=int(chosen.sum()),matched=int(control.sum()),over_matched=dm,over_uniform=du)
                if p=='selected':
                    qualifies_secondary &= min(dm[0],du[0])>=4/64 and dm[1]>0 if q else min(dm[0],du[0])>=-3/64
        effect=by['selected']['paired']
        practical &= effect[0]>=6/64 and effect[1]>0 if q else effect[0]>=-3/64
        absolute &= by['selected']['adapted']>=48
        comp[key]=by
    confirmation=home/'uncertain-repair-confirmation/final.json'
    if confirmation.exists():
        reference=json.loads(confirmation.read_text())['systems']
        for key,arms in comp.items():
            for field in ('original','possible'):
                assert reference[key][field]==arms['selected'][field]
    (root/'final.json').write_text(json.dumps(dict(verified=n_verified,results=stats,comparisons=comp,practical=bool(practical),
                                                   absolute=bool(absolute),replicate=bool(practical or absolute),curriculum_qualifies=bool(qualifies_secondary)),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('train','assess'))
    p.add_argument('root',type=Path)
    p.add_argument('out',nargs='?',type=Path)
    args=p.parse_args()
    if args.mode=='train':
        from dense_motion.uncertain_pair_curriculum import train_secondary
        train(args.root,args.out,lock='selected-lessons-lock.json',arms=('mixed_vector',))
        train_secondary(args.root,args.out)
    else:
        compare(args.root)
