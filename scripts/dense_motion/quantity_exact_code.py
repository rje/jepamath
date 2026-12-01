"""Positive control granting cardinality while keeping the action learner and physical targets fixed."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np

from dense_motion.quantity_operator_sign import evaluate_lessons
from dense_motion.quantity_range import prepare as prepare_scenes


def stage(root):
    home=root.parent
    dest=root/'upload';dest.mkdir(parents=True,exist_ok=True)
    source=home/'quantity-worked-format/upload'
    with np.load(source/'student.npz') as z:
        old=z['events']
        stock=np.broadcast_to(np.arange(2,6)[None,:,None,None],z['stock'].shape).astype('f').copy()
        label=z['labels'];match=z['matches']
    ids=[]
    with np.load(home/'quantity-physical-operator/upload/operator.npz') as z:
        np.testing.assert_array_equal(old,z['events']);ids=z['event_ids']
    ns=[]
    for ident in ids:
        with np.load(home/'quantity-physical-operator/events'/f'{ident}.npz') as z:ns.append(z['n'].item())
    n=np.array(ns)
    assert set(n)=={3,5}
    e=np.stack([np.stack(pair,1) for pair in [(n,n-1),(n,n),(n-1,n)]],axis=1)
    events=np.broadcast_to(e[:,:,:,None,None],old.shape).astype('f').copy()
    file=dest/'student.npz'
    np.savez_compressed(file,stock=stock,events=events,matches=match,labels=label)
    shutil.copy2(source/'demo-pools.npz',dest/'demo-pools.npz')
    lock=hashlib.sha256(file.read_bytes()).hexdigest()
    Path(__file__).with_name('quantity-exact-lock.json').write_text(json.dumps({'student.npz':lock})+'\n')
    (root/'preflight.json').write_text(json.dumps(dict(qualified=True,films=len(n),film_starts=sorted(set(ns)),lessons=len(stock),distinct_stock_codes=4,teacher_shape=list(label.shape)),indent=2)+'\n')


def lessons(ids,values,bank):
    pairs=(values[::2]+values[1::2])*.5
    rng=np.random.default_rng(bank);mem=[];labels=[];cells=[]
    for i,pair in enumerate(pairs):
        for rank in (0,1):
            order=rng.permutation(4);labels.append(order)
            encoded=np.repeat(pair[rank::2,:,None],32,axis=2)
            mem.append(encoded[np.argsort(order)]);cells.append(ids[2*i]%1000000//10000)
    return np.asarray(mem),np.asarray(labels),None,np.asarray(cells)


def run_test(root,data,bank,tag,low,require_gain):
    out=root/tag;out.mkdir(exist_ok=True)
    evaluate_lessons(root.parent,data,bank,out,low,root/'results')
    z=json.loads((out/'scores.json').read_text())
    joint=np.asarray(z['both_assignments'])
    gain=(joint[...,0]-joint[...,1])
    passed=z['qualified'] and (not require_gain or bool((gain>=.20).all()))
    (out/'decision.json').write_text(json.dumps(dict(qualified=passed,behavior=z['qualified'],joint_gain=gain.tolist()),indent=2)+'\n')
    return passed


def detected(root,folder,bank,tag):
    admission=json.loads((folder/'admission.json').read_text())
    if not admission['qualified']:return False
    ids=admission['selected'];observed=[]
    for ident in ids:
        with np.load(folder/'features'/f'{ident}.npz') as z:observed.append(z['counts'][:,0])
    return run_test(root,lessons(ids,np.array(observed),bank),bank,tag,4,True)


def evaluate(root):
    home=root.parent
    ids=json.loads((home/'quantity-range-wider/admission.json').read_text())['selected']
    status=True
    for low,tag in [(2,'known-small'),(4,'known-large')]:
        values=np.broadcast_to((np.arange(8)//2+low)[None,:,None],(len(ids),8,2))
        status=run_test(root,lessons(ids,values,722),722,tag,low,low==4) and status
    actual=detected(root,home/'quantity-range-wider',722,'detected')
    if status and actual:
        fresh=home/'quantity-exact-confirm'
        prepare_scenes(fresh,742)
        detected(root,fresh,742,'independent')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--evaluate',action='store_true')
    a=p.parse_args()
    if a.evaluate:evaluate(a.root.resolve())
    else:stage(a.root.resolve())
