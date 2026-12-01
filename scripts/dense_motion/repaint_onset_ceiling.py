"""Diagnose the starting graph of a single unedited passive movie."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch

from dense_motion.group_consistency import correct
from dense_motion.native_marker_recovery import readers
from dense_motion.repaint_extra_links import forest
from dense_motion.repaint_folded_transfer import load_rows,trained
from dense_motion.repaint_persistent_groups import reading
from dense_motion.sideways_contact_transfer import render,settings,coatings
from dense_motion.two_weak_probes import components


def result(row, pick):
    n, group = components(row['n'],row['pair'][pick])
    return np.array([int(correct(row,pick)),int(n==len(set(row['tr']))),1]),group


@torch.inference_mode()
def one(root,p,path):
    torch.set_num_threads(1)
    ident=int(path.name.split('.')[0])
    dest=root/str(p)/f'{ident}.npz'
    if dest.exists():
        return
    home=root.parent
    source=home/'repaint-folded-teaching'
    rows=load_rows(path)
    movement,_=readers(home)
    c,k=divmod((ident-p*1000000)//1000,200)
    flags=np.ones((2,2,2,3,2),bool)
    queries=np.zeros((*flags.shape,3),int)
    structure=np.zeros((2,2,2,4),int)
    transport=np.zeros((2,2,2,2),int)
    for g,q,t in np.ndindex(2,2,2):
        film=render(ident,c,k,4,settings(101+c,k,4,False),coatings(ident,c,k,False)[q],
                    sign=t,strength=.48,early_rotation=True,chain_arrangement=('open','folded')[g],fold_clearance=True)
        for s in (0,1):
            net,=trained(source,(1226-p,),s,'material')
            for w in range(8):
                pair,decision,tracks=reading(home,film,w,s,movement[s])
                first=rows[g,0,q,t,s,0,w]
                end=rows[g,0,q,t,s,1,w]
                np.testing.assert_array_equal(pair,first['pair'])
                np.testing.assert_array_equal(decision,first['frozen_join'])
                y=first['prior_y']
                active=first['active_y']
                logits=net(torch.from_numpy(first['prior_x'])).numpy()
                regular=forest(first['n'],pair,np.argsort(-logits,kind='stable'))
                tier=np.where(y==1,0,np.where(y==0,2,1))
                oracle=forest(first['n'],pair,np.lexsort((np.arange(len(pair)),-logits,tier)))
                if w==0 and t==0:
                    known=np.isfinite(y)
                    structure[g,s,q]=[len(y),known.sum(),(y==1).sum(),((y==1)&~regular).sum()]
                else:
                    ref=rows[g,0,q,0,s,0,0]
                    np.testing.assert_array_equal(y,ref['prior_y'])
                    np.testing.assert_array_equal(pair,ref['pair'])
                transport[g,s,q]+=[tracks is not None,1]
                for arm,pick in enumerate((regular&decision,oracle&decision,oracle&np.where(np.isfinite(active),active==1,decision))):
                    initial,group=result(first,pick)
                    if tracks is None:
                        logits_end=net(torch.from_numpy(end['prior_x'])).numpy()
                        mask=forest(end['n'],end['pair'],np.argsort(-logits_end,kind='stable'))
                        final=result(end,mask&end['frozen_join'])[0]
                    else:
                        group=group[tracks]
                        edges=np.transpose(np.triu_indices(end['n'],1))
                        final=result(dict(end,pair=edges),group[edges[:,0]]==group[edges[:,1]])[0]
                    for d,val in enumerate((initial,final)):
                        flags[g,s,q,arm,d]&=bool(val[0])
                        queries[g,s,q,arm,d]+=val
    matched=home/'repaint-persistent-groups'/str(p)/dest.name
    if matched.exists():
        with np.load(matched) as earlier:
            np.testing.assert_array_equal(flags[...,0,:].all(-1),earlier['flags'][...,1,0])
            np.testing.assert_array_equal(queries[...,0,:,:].sum(-2),earlier['queries'][...,1,0,:][...,[0,1,3]])
    tmp=dest.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,flags=flags,queries=queries,structure=structure,transport=transport)
    tmp.replace(dest)


def run(root):
    home=root.parent
    passed=True
    banks={}
    for p in (612,614):
        dst=root/str(p)
        dst.mkdir(parents=True,exist_ok=True)
        paths=sorted((home/'repaint-folded-teaching'/str(p)).glob('*.pkl.gz'))
        with ProcessPoolExecutor(10) as pool:
            jobs=[pool.submit(one,root,p,path) for path in paths]
            for job in jobs:
                job.result()
        raw={k:[] for k in ('flags','queries','structure','transport')}
        for path in paths:
            with np.load(dst/(path.name.split('.')[0]+'.npz')) as z:
                for k in raw:
                    raw[k].append(z[k])
        flags,queries,struct,transport=(np.stack(v) for v in raw.values())
        f=flags.all(-1);whole=f.sum(0);n=len(f)
        q=queries.sum((0,-2))
        a=q[...,0]/q[...,2]
        s=struct.sum(0)
        cov=transport.sum(0)
        misses=(struct[...,3]>0).any(axis=(1,3)).sum(0)
        criteria=dict(coverage=bool((s[1,:,:,1]>=.90*s[1,:,:,0]).all()),
            transport=bool((cov[1,:,:,0]>=.85*cov[1,:,:,1]).all()),
            all_folded=bool((whole[1,:,:,1]>=.75*n).all()),
            tray_complete_gain=bool(((whole[1,:,0,1]-whole[1,:,0,0])>=.1*n).all()),
            tray_query_gain=bool((a[1,:,0,1]-a[1,:,0,0]>=.03).all()),
            teachable_layouts=bool((misses>=12).all()))
        passed &= all(criteria.values())
        banks[p]=dict(original_attempts=64,verified=n,criteria=criteria,whole=whole.tolist(),
            whole_of_attempted=(whole/64).tolist(),query_by_pose=queries.sum(0).tolist(),
            complete_by_pose=flags.sum(0).tolist(),rescued=(~f[...,0,None]&f).sum(0).tolist(),
            lost=(f[...,0,None]&~f).sum(0).tolist(),onset= s.tolist(),track=cov.tolist(),
            missed_by_seed=misses.tolist(),missed_by_shape_seed_paint=(struct[...,3]>0).sum(0).tolist())
    (root/'result.json').write_text(json.dumps(dict(qualified=passed,banks=banks,
        arms=['ordinary','correct_possible_rank','correct_possible_and_active'],
        onset=['candidates','known','known_possible','possible_excluded'],query=['exact','count','attempts']),
        indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    run(parser.parse_args().root)
