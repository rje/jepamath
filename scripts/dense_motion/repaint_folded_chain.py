"""Orthogonal open and folded chains with a matched intervention on physical proximity."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import combinations
import json
from pathlib import Path
import numpy as np
import torch
from dense_motion.connector_coat_data import painted_owners
from dense_motion.group_consistency import correct
from dense_motion.native_marker_recovery import readers
from dense_motion.passive_proposal_ceiling import outcome
from dense_motion.repaint_extra_links import forest
from dense_motion.repaint_factorial_teaching import ordinary_rows
from dense_motion.repaint_filmed_neighbors import features
from dense_motion.repaint_neighbor_score import models
from dense_motion.repaint_scale_displacement import owners
from dense_motion.sideways_contact_transfer import coatings,render,settings
from dense_motion.three_cap_assembly import Reject

SHAPES=('open','folded')


@torch.inference_mode()
def scene(root,panel,c,k,*,clearance=False):
    torch.set_num_threads(1)
    home=root.parent;ident=panel*1000000+c*200000+k*1000
    folder=root/str(panel);path=folder/f'{ident}.npz'
    if path.exists() or path.with_suffix('.rejected').exists():return
    paint=settings(101+c,k,4,True);coats=coatings(ident,c,k,True)
    edge_presence=np.zeros((2,2,2,2,2),int)
    reference=None;material=None;shortcut=np.zeros((2,2,2,2),bool)
    score=panel in (606,610)
    flags=np.ones((2,2,2,2,5),bool)
    if score:
        teacher=home/'repaint-filmed-neighbors';decision=json.loads((teacher/'training.json').read_text())
        selected=decision['selected'];nets=models(teacher,(509,511));heads,cuts=readers(home)
    try:
        for shape,a,q,t in np.ndindex(2,2,2,2):
            renderer=partial(render,sign=t,strength=(.48,.96)[a],early_rotation=True,chain_arrangement=SHAPES[shape],fold_clearance=clearance)
            film=renderer(ident,c,k,4,paint,coats[q]);movie=film['movies'];caps=film['track_masks']
            np.testing.assert_array_equal(movie[:,0],np.broadcast_to(movie[0,0],movie[:,0].shape))
            if material is None:material=film['area']
            np.testing.assert_allclose(film['area'],material,rtol=1e-12)
            if (caps.sum((-1,-2))<12).any() or (caps.sum(2)>1).any():raise Reject('Cap footprint missing or overlapping')
            tr=owners(film)
            if tr is None:tr=painted_owners(film,ident,c,k,paint,coats[q],renderer)
            if (tr<0).any():raise Reject('Missing filmed ownership')
            rel=tr[...,None]==tr[...,None,:]
            np.testing.assert_array_equal(rel[0],rel[1])
            if reference is None:reference=rel
            np.testing.assert_array_equal(reference,rel)
            assert len({v.tobytes() for v in rel[0]})==8
            pairs=np.array(list(combinations(range(4),2)))
            physical=rel[0].mean(0)[tuple(pairs.T)]>=.5
            np.testing.assert_array_equal(pairs[physical],np.array([[0,1],[1,2],[2,3]]))
            coords=np.array([np.argwhere(m).mean(0) for m in caps[0,0]])
            length=np.linalg.norm(coords[pairs[:,1]]-coords[pairs[:,0]],axis=1)
            geometric=forest(4,pairs,np.argsort(length,kind='stable'))
            shortcut[shape,a,q,t]=not np.array_equal(physical,geometric)
            if not score:continue
            for s,d,w,row in ordinary_rows(film,tr,home):
                edges=heads[s](torch.from_numpy(row['x'])).numpy()>(cuts[s] if a else 0.)
                anchors=row['anchor'];observed={tuple(sorted(pair)) for pair in row['pair']}
                for cap_a,cap_b in pairs[physical]:
                    va,vb=anchors[[cap_a,cap_b]];edge_presence[shape,a,s,q]+=[min(va,vb)>=0 and tuple(sorted((va,vb))) in observed,1]
                tree=forest(row['n'],row['pair'],np.argsort(row['x'][:,0],kind='stable'))
                x=torch.from_numpy(features(row));methods=[edges,edges&tree]
                for arm in (selected,'shuffled'):
                    yes=np.mean([net(x).numpy() for net in nets[s,arm]],axis=0)>0
                    methods.append(edges&yes)
                hits=[correct(row,b) for b in methods]
                flags[shape,a,s,q]&=[*hits,any(hits) or outcome(row)=='possible']
    except Reject as ex:
        path.with_suffix('.rejected').write_text(str(ex));return
    np.savez_compressed(path,shortcut=shortcut,material=material,flags=flags,edge_presence=edge_presence)


def study(root,panel,*,clearance=False):
    folder=root/str(panel);folder.mkdir(exist_ok=True,parents=True)
    ranks=2 if panel in (604,608) else 16
    with ProcessPoolExecutor(12) as pool:
        jobs=[pool.submit(scene,root,panel,c,k,clearance=clearance) for c,k in np.ndindex(4,ranks)]
        for j in jobs:j.result()
    flags=[];changed=[];rejections={};coverage=np.zeros((2,2,2,2,2),int)
    for c,k in np.ndindex(4,ranks):
        path=folder/f'{panel*1000000+c*200000+k*1000}.npz'
        if not path.exists():
            rejections[path.stem]=path.with_suffix('.rejected').read_text();flags.append(np.zeros((2,2,2,2,5),bool))
        else:
            with np.load(path) as z:
                flags.append(z['flags']);changed.append(z['shortcut'])
                if 'edge_presence' in z:coverage+=z['edge_presence']
    n=len(changed);flags=np.stack(flags);changed=np.array(changed).reshape(-1,2,2,2,2)
    open_ok=int((~changed[:,0]).all((1,2,3)).sum());fold=int(changed[:,1].all((1,2,3)).sum())
    out=dict(requested=4*ranks,verified=n,rejected=rejections,open_physical_tree=open_ok,fold_nonphysical_tree=fold,
             shortcut_counts=changed.sum(0).tolist())
    if panel in (604,608):out['qualifies']=n==8 and open_ok==8 and fold>=6
    else:
        total=flags.sum(0);gain=flags[...,2].astype(int)-flags[...,1]
        ids=np.random.default_rng(panel).integers(64,size=(10000,64))
        lo,hi=np.quantile(gain[ids].sum(1),[.025,.975],axis=0)
        diff=flags[:,1,...,2].astype(int)-flags[:,0,...,2]
        low,high=np.quantile(diff[ids].sum(1),[.025,.975],axis=0)
        robust=bool(n>=61 and (total[...,2]>=48).all() and (diff.sum(0)>=-5).all())
        out['physical_edges_present']=coverage.tolist()
        out.update(arms=['dense','spatial','selected','shuffled','region_ceiling'],complete=total.tolist(),robust=robust,
                   overcomes_proximity=bool(robust and (gain.sum(0)[1,0,:,1]>=4).all() and (lo[1,0,:,1]>0).all()),
                   vs_spatial=dict(gain=gain.sum(0).tolist(),lower=lo.tolist(),upper=hi.tolist()),
                   folded_minus_open=dict(gain=diff.sum(0).tolist(),lower=low.tolist(),upper=high.tolist()))
    (root/f'{panel}.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--confirm',action='store_true');p.add_argument('--clearance',action='store_true');a=p.parse_args()
    if a.confirm:
        assert json.loads((a.root/'604.json').read_text())['qualifies']
        assert json.loads((a.root.parent/'repaint-filmed-neighbors/602.json').read_text())['qualifies']
        if a.clearance:assert json.loads((a.root/'608.json').read_text())['qualifies']
        study(a.root,610 if a.clearance else 606,clearance=a.clearance)
    else:
        study(a.root,604,clearance=a.clearance)
        if a.clearance and json.loads((a.root/'604.json').read_text())['qualifies']:
            study(a.root,608,clearance=True)
