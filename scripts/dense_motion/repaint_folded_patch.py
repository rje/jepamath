"""Compare fixed appearance priors on the original folded passive movies."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import torch

from dense_motion.appearance_lesson_data import patches
from dense_motion.appearance_lesson_fit import model
from dense_motion.appearance_lesson_score import scores
from dense_motion.group_consistency import correct
from dense_motion.motion_evidence_held import window
from dense_motion.native_marker_recovery import nearby_pairs
from dense_motion.repaint_extra_links import forest
from dense_motion.repaint_folded_predict import observe
from dense_motion.repaint_folded_transfer import load_rows, trained
from dense_motion.sideways_contact_transfer import coatings, render, settings
from dense_motion.two_weak_probes import components

ARMS = ['material', 'direct_patch', 'colift_patch', 'middle_blinded']
TRACE = ['mapping_unavailable', 'candidate_absent', 'excluded_by_forest',
         'movement_rejected', 'direct_join_accepted', 'indirect_recovery']


@lru_cache(maxsize=4)
def patch_model(home, seed, arm):
    net = model().eval()
    file = home/'direct-connection-489'/'results'/f'{seed}-{arm}-8000.pt'
    net.load_state_dict(torch.load(file, map_location='cpu', weights_only=True))
    return net


def index_pair(row, caps):
    regions = row['anchor'][list(caps)]
    for cap, region in zip(caps, regions):
        if region < 0 or (row['anchor'] == region).sum() != 1 or row['ov'][region,cap] <= .5*row['area'][cap]:
            return None, None
    index = np.flatnonzero(np.all(row['pair'] == np.sort(regions), axis=1))
    return regions, int(index[0]) if len(index) else None


@torch.inference_mode()
def one(root, panel, ident):
    torch.set_num_threads(1)
    dst = root/f'{ident}.npz'
    if dst.exists():
        return
    home = root.parent
    source = home/'repaint-folded-teaching'
    archive = load_rows(source/str(panel)/f'{ident}.pkl.gz')
    camera, rank = divmod((ident-panel*1000000)//1000, 200)
    shape = (2,2,2,len(ARMS))
    whole = np.ones(shape, bool)
    total = np.zeros((*shape,3), int)
    trace = np.zeros((*shape,len(TRACE)), int)
    ranking = np.full(shape, np.nan)
    for geom, paint, turn in np.ndindex(2,2,2):
        film = render(ident,camera,rank,4,settings(101+camera,rank,4,False),
                      coatings(ident,camera,rank,False)[paint],sign=turn,strength=.48,
                      early_rotation=True,chain_arrangement=('open','folded')[geom],fold_clearance=True)
        for seed in (0,1):
            material, = trained(source,(1226-panel,),seed,'material')
            for world, clip in enumerate(film['movies']):
                centers, _, _ = observe(home,clip,film['empty'],window(film),seed)
                for end, frame in enumerate((0,4)):
                    row = archive[geom,0,paint,turn,seed,end,world]
                    pair = nearby_pairs(centers[frame])
                    np.testing.assert_array_equal(pair,row['pair'])
                    raw = np.asarray(patches(centers[frame],pair,clip[frame],film['empty']))
                    material_logits = material(torch.from_numpy(row['prior_x'])).numpy()
                    predictions = [material_logits]
                    if len(pair):
                        blind = raw.copy()
                        blind[:,:3,:,8:16] = raw[:,3:,:,8:16]
                        for arm, image in [('direct',raw),('colift',raw),('direct',blind)]:
                            predictions.append(1-scores(patch_model(home,seed,arm),image,'full'))
                    else:
                        predictions += [np.empty(0)]*3
                    regions, bc = index_pair(row,(1,2))
                    _, ad = index_pair(row,(0,3))
                    outer = np.array_equal(np.diff(row['tr']) != 0,[True,False,True])
                    for a, logits in enumerate(predictions):
                        key = (geom,seed,paint,a)
                        mask = forest(row['n'],pair,np.argsort(-logits,kind='stable'))
                        selected = mask & row['frozen_join']
                        count, groups = components(row['n'],pair[selected])
                        exact = correct(row,selected)
                        whole[key] &= exact
                        total[key] += [exact,count == len(set(row['tr'])),1]
                        if (world,turn,end) == (0,0,0) and bc is not None and ad is not None:
                            ranking[key] = float(logits[bc]>logits[ad]) + .5*float(logits[bc]==logits[ad])
                        if outer:
                            if regions is None:
                                category = 0
                            elif bc is None:
                                category = 1
                            elif not mask[bc]:
                                category = 2
                            elif not selected[bc]:
                                category = 3
                            else:
                                category = 4
                            trace[key][category] += 1
                            if regions is not None and category != 4 and groups[regions[0]] == groups[regions[1]]:
                                trace[key][5] += 1
    tmp = dst.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,whole=whole,total=total,trace=trace,ranking=ranking)
    tmp.replace(dst)


def run(root):
    root.mkdir(exist_ok=True)
    source = root.parent/'repaint-folded-teaching'
    excludes = json.loads((source/'pose-swap-layouts.json').read_text())
    panels = {}
    for panel in (612,614):
        ids = sorted(int(path.name.split('.')[0]) for path in (source/str(panel)).glob('*.pkl.gz'))
        selected = []
        for c in range(4):
            available = [i for i in ids if (i-panel*1000000)//200000==c and
                         (k:=(i//1000)%200)>=2 and [c,k] not in excludes[str(panel)]]
            assert len(available)>=2
            selected.extend(available[:2])
        panels[panel] = selected
    manifest = root/'layout-ids.json'
    encoded = json.dumps(panels,indent=2)+'\n'
    if manifest.exists():
        assert manifest.read_text()==encoded
    else:
        manifest.write_text(encoded)
    budgets = {}
    passed = True
    for p, ids in panels.items():
        with ProcessPoolExecutor(6) as pool:
            jobs = [pool.submit(one,root,p,i) for i in ids]
            for j in jobs:
                j.result()
        blocks = {k:[] for k in ('whole','total','trace','ranking')}
        for i in ids:
            with np.load(root/f'{i}.npz') as data:
                for k in blocks:
                    blocks[k].append(data[k])
        whole, total, trace, rank = (np.stack(a) for a in blocks.values())
        complete = whole.sum(0)
        gain = complete[...,1]-complete[...,0]
        n = np.isfinite(rank).sum(0)
        credit = np.nansum(rank,axis=0)
        passes = bool((gain[1,:,0]>=2).all() and (gain>=-1).all() and
                      (n[1,:,0,1]>=6).all() and (credit[1,:,0,1]>.5*n[1,:,0,1]).all() and
                      (credit[1,:,0,1]>credit[1,:,0,3]).all())
        passed &= passes
        budgets[p] = dict(qualifies=passes,complete=complete.tolist(),queries=total.sum(0).tolist(),
                          trace=trace.sum(0).tolist(),rank_sum=credit.tolist(),rank_support=n.tolist())
    (root/'result.json').write_text(json.dumps(dict(qualified=passed,arms=ARMS,trace_fields=TRACE,
         query_fields=['exact','correct_count','attempted'],banks=budgets),indent=2)+'\n')


if __name__=='__main__':
    args = argparse.ArgumentParser()
    args.add_argument('root',type=Path)
    run(args.parse_args().root)
