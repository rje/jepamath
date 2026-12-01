"""Can a choice between two complete two-endpoint answers cover all three development tasks?"""
import argparse,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from dense_motion.connector_coat_data import label_graph
from dense_motion.repaint_folded_predict import predict_tracked
from dense_motion.repaint_folded_transfer import load_rows
from dense_motion.shared_ownership_pack import clips


def folded_old(root,family,p):
    home=root.parent;bank=int(family[-3:])
    ref=load_rows(home/'repaint-folded-teaching'/str(bank)/(p.stem+'.pkl.gz'))
    exact=np.zeros((2,2,2,8,2,2),bool)
    for (g,q,t,w),clip,empty,keep,_,num in clips(home,family,p):
        for s in (0,1):
            answers=predict_tracked(home,clip,empty,keep,s,(1226-bank,),'movie')
            for d,answer in enumerate(answers):
                row=ref[g,0,q,t,s,d,w];group=np.array(answer['region_groups']);n=len(group)
                assert n==row['n'] and num==len(set(row['tr']))
                pairs=np.transpose(np.triu_indices(n,1))
                joined=group[pairs[:,0]]==group[pairs[:,1]]
                exact[g,q,t,w,s,d]=answer['count']==num and label_graph(n,pairs,joined,row['anchor'],row['ov'],row['area'],row['tr'])
    with np.load(home/'repaint-forecast-pixels/evaluation'/str(bank)/p.name) as z:
        np.testing.assert_array_equal(exact.sum((2,3)).transpose(0,2,1,3),z['queries'][:,:,:,3,:,0])
    return exact


def one(root,family,p):
    torch.set_num_threads(1);home=root.parent
    dest=root/family/p.name
    if dest.exists():return
    with np.load(home/'shared-ownership/evaluation'/family/p.name) as z:new=z['exact'][...,0,:]
    if family.startswith('folded'):
        old=folded_old(root,family,p)
    elif family=='mixed_dev':
        with np.load(home/'mixed-whole-bodies'/p.name) as z:old=z['exact'][...,0,:]
    else:
        with np.load(home/'original-count-transfer/scored'/p.name) as z:old=z['hits'][...,0]
    a=old.all(-1);b=new.all(-1)
    tmp=dest.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,methods=np.stack((a,b,a|b),axis=-1))
    tmp.replace(dest)


def run(root):
    root.mkdir(exist_ok=True);home=root.parent
    previous=json.loads((home/'shared-ownership/training.json').read_text())
    assert previous['checks']['mixed_absolute'] and previous['checks']['cylinder_absolute'] and not previous['qualified']
    files={};report={};checks={}
    for f,n in [('mixed_dev',16),('cylinder_dev',32),('folded612',55),('folded614',63)]:
        (root/f).mkdir(exist_ok=True)
        files[f]=sorted((home/'shared-ownership/evaluation'/f).glob('*.npz'))
        assert len(files[f])==n
    with ProcessPoolExecutor(8) as pool:
        jobs=[pool.submit(one,root,f,p) for f in files for p in files[f]]
        for j in jobs:j.result()
    for f,paths in files.items():
        items=[]
        for p in paths:
            with np.load(root/f/p.name) as z:items.append(z['methods'])
        hits=np.stack(items);winner=hits[...,0].astype(int)+2*hits[...,1].astype(int)
        freq=[[(winner[...,s]==j).sum().item() for j in range(4)] for s in (0,1)]
        if f=='mixed_dev':
            units=hits.all((1,2)).sum(0)
            reference=np.array(previous[f]['complete'])
            np.testing.assert_array_equal(units[:,0],[0,0]);np.testing.assert_array_equal(units[:,1],reference[:,0])
            checks[f]=bool((units[:,2]>=12).all() and (units[:,2,None]-reference[:,1:]>=2).all())
        elif f=='cylinder_dev':
            units=hits.all(2).reshape(32,2,4,2,3).sum((0,2))
            np.testing.assert_array_equal(units[...,1],np.array(previous[f]['stock'])[...,0])
            np.testing.assert_array_equal(units[...,0],previous[f]['baseline'])
            checks[f]=bool((units[...,2]>=.8*128).all() and (units[...,2]>=units[...,0]-2).all())
        else:
            units=hits.all((3,4)).sum(0).transpose(0,2,1,3)
            np.testing.assert_array_equal(units[...,1],np.array(previous[f]['complete'])[...,0])
            np.testing.assert_array_equal(units[...,0],previous[f]['previous'])
            checks[f]=bool((units[...,2]>=units[...,0]-2).all() and (units[1,:,1,2]>=.75*len(hits)).all())
        report[f]=dict(layouts=len(hits),complete=units.tolist(),movie_frequency=freq)
    (root/'ceiling.json').write_text(json.dumps(dict(methods=['original','shared','either_entire_movie'],categories=['both_wrong','original_only','shared_only','both_correct'],families=report,checks=checks,attainable=all(checks.values())),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);run(p.parse_args().root)
