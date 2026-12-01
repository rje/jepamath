"""Stage separate teaching layouts and audit filmed ownership on the frozen region proposals."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse, hashlib, json
import numpy as np
import torch
from dense_motion.mixed_body_transfer import film
from dense_motion.three_cap_assembly import Reject
from dense_motion.original_count_transfer import stage as cylinders
from dense_motion.repaint_folded_predict import observe


def mixed(root, cell, rank, panel=644):
    torch.set_num_threads(1)
    ident = panel*1000000 + 10000*cell + rank
    p = root/'mixed'/f'{ident}.npz'; rejected = p.with_suffix('.rejected')
    if rejected.exists() or p.exists():
        return
    try:
        data = film(ident, cell, rank)
    except Reject as exc:
        rejected.write_text(str(exc));return
    evidence = np.zeros((2,5),int)
    for grow, split, seed in np.ndindex(2,2,2):
        centers,_,_ = observe(root.parent,data['clips'][grow,split],data['empty'],data['keep'],seed)
        for end,t in enumerate((0,4)):
            xy = np.rint(centers[t]).astype(int).reshape(-1,2)
            target = data['owners'][grow,split,end][tuple(xy.T)]
            pairs = np.transpose(np.triu_indices(len(target),1))
            left,right = target[pairs].T
            good = (left>0) & (right>0)
            missed = (2+split)-len(set(target)-{0})
            evidence[seed] += [((left==right)&good).sum(), ((left!=right)&good).sum(),
                               (target==0).sum(), missed, 2+split]
    tmp=p.with_suffix('.tmp.npz')
    np.savez_compressed(tmp, **data, evidence=evidence)
    tmp.replace(p)


def run(root):
    root.mkdir(exist_ok=True)
    for name in ('cylinders','mixed'):(root/name).mkdir(exist_ok=True)
    with ProcessPoolExecutor(8) as pool:
        tasks = [pool.submit(mixed,root,c,k) for c,k in np.ndindex(4,16)]
        tasks.extend(pool.submit(cylinders,root/'cylinders',c,k,646) for c,k in np.ndindex(4,8))
        for t in tasks:t.result()
    home=root.parent; used={}; report={}
    for name, folder, expected, teaching in (('mixed_dev',home/'mixed-whole-bodies',16,False),
            ('cylinder_dev',home/'original-count-transfer',32,False),('mixed_train',root/'mixed',64,True),
            ('cylinder_train',root/'cylinders',32,True)):
        paths=sorted(folder.glob('[0-9]*.npz'));rejections={p.stem:p.read_text() for p in folder.glob('*.rejected')}
        assert len(paths)+len(rejections)==expected
        hashes={};evidence=[]
        for p in paths:
            with np.load(p) as z:
                digest=hashlib.sha256(z['clips'].tobytes()).hexdigest()
                if digest in used or p.stem in used.values():raise ValueError('Duplicate physical layout')
                used[digest]=p.stem;hashes[p.stem]=digest
                if teaching and 'evidence' in z:evidence.append(z['evidence'])
        rec=dict(attempted=expected,admitted=len(paths),rejected=rejections,hashes=hashes)
        if evidence:
            e=np.stack(evidence)
            rec.update(measures=['same_pairs','different_pairs','unassigned_centers','missing_bodies','bodies'],
                       totals_by_seed=e.sum(0).tolist(),both_classes_per_seed=(e[:,:,:2]>0).all(-1).sum(0).tolist())
        report[name]=rec
    m=report['mixed_train'];c=report['cylinder_train']
    ok=m['admitted']>=48 and c['admitted']>=24 and min(m.get('both_classes_per_seed',[0]))>=32
    (root/'source-quality.json').write_text(json.dumps(dict(qualified=ok,sets=report),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);run(p.parse_args().root)
