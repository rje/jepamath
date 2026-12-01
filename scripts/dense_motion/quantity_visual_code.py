"""Construct a matched operation-training bundle from the calibrated visual code only."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np


def prepare(root):
    home=root.parent;unit=home/'quantity-unit-code'
    assert json.loads((unit/'independent/decision.json').read_text())['qualified']
    pairs=json.loads((home/'quantity-successor-reduced/admission.json').read_text())['ids']
    with np.load(unit/'results/unit.npz') as z:w=z['w'][:,:,0]
    bank=[]
    for pair in pairs:
        codes=[]
        for ident in pair:
            with np.load(home/'quantity-successor-source/sum-features'/f'{ident}.npz') as z:
                codes.append(np.einsum('ksf,sf->ks',z['summed'][:,0],w))
        average=np.mean(codes,0)
        bank.extend([average[rank::2] for rank in (0,1)])
    with np.load(home/'quantity-physical-operator/upload/operator.npz') as z:ids=z['event_ids']
    events=[]
    for ident in ids:
        with np.load(home/'quantity-physical-operator/event-sums'/f'{ident}.npz') as z:
            both=np.einsum('rtsf,sf->rts',z['summed'],w)
        events.append(np.stack([both[0],np.repeat(both[0,:1],2,0),both[1]]))
    stock=np.repeat(np.array(bank)[...,None],32,-1).astype('f')
    event=np.repeat(np.stack(events)[...,None],32,-1).astype('f')
    assert np.isfinite(stock).all() and np.isfinite(event).all()
    source=home/'quantity-worked-format/upload';upload=root/'upload';upload.mkdir(parents=True,exist_ok=True)
    with np.load(source/'student.npz') as z:
        assert z['events'].shape==event.shape and z['stock'].shape==stock.shape
        matches=z['matches'];labels=z['labels']
    file=upload/'student.npz'
    np.savez_compressed(file,stock=stock,events=event,matches=matches,labels=labels)
    with np.load(file) as z:
        np.testing.assert_array_equal(z['matches'],matches);np.testing.assert_array_equal(z['labels'],labels)
    shutil.copy2(source/'demo-pools.npz',upload/'demo-pools.npz')
    digest=hashlib.sha256(file.read_bytes()).hexdigest()
    Path(__file__).with_name('quantity-visual-code-lock.json').write_text(json.dumps({'student.npz':digest})+'\n')
    (root/'preflight.json').write_text(json.dumps(dict(qualified=True,source_layouts=len(pairs)*2,independent_lessons=len(bank),
         event_films=len(ids),matched_query_answer_pairs=len(matches),sha256=digest,
         unique_visual_stock_values=[len(np.unique(stock[:,:,s,0])) for s in (0,1)]),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path)
    prepare(p.parse_args().root.resolve())
