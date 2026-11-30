"""Evaluate directional practice against its control and starting head on fixed video panels."""
import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import torch

from dense_motion.direction_practice_fit import ARMS, END, reader, read
from dense_motion.temporal_connection_fit import tensors
from dense_motion.temporal_connection_score import (
    physical_queries, length_counts, components, memory_score, describe, draws, PAINTS
)


@torch.inference_mode()
def predictions(root, bank, seed, baseline):
    x, base = tensors(bank)
    files = {'start': root.parent/'temporal-connection'/'results'/f'{seed}-temporal-8000.pt'}
    if not baseline:
        files.update({arm: root/'results'/f'{seed}-{arm}-{END}.pt' for arm in ARMS})
    for arm, file in files.items():
        net = reader().eval()
        net.load_state_dict(torch.load(file, weights_only=True, map_location='cpu'))
        yield arm, (base + net(x).flatten()).numpy() < 0


def branches(root, baseline, tag):
    archive, stats, effects, gates = {}, {}, {}, {}
    rd = draws(4, 16, 469817)
    for s in (0, 1):
        b = read(root.parent/'direction-balanced-held'/'bank', s)
        ids = b['ids']
        assert len(set(ids)) == len(ids) == 64 and (ids // 1000000 == 469).all()
        np.testing.assert_array_equal(archive.setdefault('ids', ids), ids)
        for arm, pred in predictions(root, b, s, baseline):
            hits, _ = physical_queries(b, pred, settings=6)
            for d in (0, 1):
                cells = []
                for q,g in product((0,1), range(3)):
                    h = hits[:,q,3*d+g]
                    key = f'{s}_{d}_{q}_{g}_{arm}'
                    joint = archive[key] = h.all((1,2))
                    stats[key] = dict(complete=describe(joint, rd), direct=describe(h.mean((1,2)), rd))
                    cells.append(joint)
                key = f'{s}_{d}_{arm}'
                obs = archive[key] = np.mean(cells, axis=0)
                stats[key] = describe(obs, rd)
                for ref in ('start', 'forward') if arm == 'balanced' else ():
                    effects[f'{key}_vs_{ref}'] = describe(obs - archive[f'{s}_{d}_{ref}'], rd)
        if not baseline:
            delta = effects[f'{s}_1_balanced_vs_forward']
            gates[s] = bool(delta[0] >= .10 and delta[1] > 0
                            and min(stats[f'{s}_{d}_balanced'][0] for d in (0,1)) >= .75
                            and min(effects[f'{s}_0_balanced_vs_{a}'][0] for a in ('start','forward')) >= -.05)
    np.savez_compressed(root/f'branch-{tag}-layouts.npz', **archive)
    (root/f'branch-{tag}.json').write_text(json.dumps(dict(systems=stats, effects=effects, gates=gates), indent=2))


def legacy(root, baseline, tag):
    rd = draws(4,16,441363)
    archive, stats, effects = {}, {}, {}
    for family, s in product(('query','length'), (0,1)):
        b = read(root.parent/'temporal-connection'/family, s)
        for arm, pred in predictions(root, b, s, baseline):
            if family == 'query':
                hit, _ = physical_queries(b, pred)
                cases = {(q,g):hit[:,q,g].all((1,2)) for q,g in product((0,1),range(5))}
            else:
                cases = {}
                for case, val in length_counts(b,pred).items():
                    expected = 1+np.array([w.bit_count() for w in range(val.shape[1])])
                    cases[case] = (val == expected).all(1)
            for case, v in cases.items():
                prefix = '_'.join(map(str,(family,s,*case)))
                k = f'{prefix}_{arm}'
                archive[k] = v
                stats[k] = describe(v,rd)
                if arm != 'start':
                    effects[k] = describe(v.astype(float)-archive[prefix+'_start'],rd)
    (root/f'legacy-{tag}.json').write_text(json.dumps(dict(systems=stats,effects=effects),indent=2))
    np.savez_compressed(root/f'legacy-{tag}-layouts.npz',**archive)


def stock_test(root, baseline, tag, panel, direction, *, source=None, reader_fn=predictions):
    folder = source if source is not None else root.parent/('temporal-connection' if panel == 465 else 'direction-balanced-stocks')
    cases, stats = {}, {}
    for s in (0,1):
        b = read(folder/('stock-features' if direction == 'forward' else 'reverse-stock-features'),s)
        ids = b['ids']
        assert len(set(ids)) == len(ids) == 64 and (ids//1000000 == panel).all()
        if s:
            np.testing.assert_array_equal(ids, first_ids)
        first_ids = ids
        indices = {v:i for i,v in enumerate(ids)}
        for arm,v in reader_fn(root,b,s,baseline):
            counts = np.full((64,4,8),-1)
            xy = np.zeros((*counts.shape,2))
            native = np.full_like(counts,-1)
            off = 0
            for row, (ident,paint,visit,n,k) in enumerate(b['rows']):
                sl = slice(off,off+k)
                off += k
                ix = (indices[ident],paint,visit)
                assert counts[ix] < 0
                counts[ix] = components(n,b['pair'][sl][v[sl]])[0]
                xy[ix] = b['xy'][row]
                native[ix] = n
            assert off == len(v) and (counts >= 0).all()
            cases[s,arm] = (counts,xy,native)
    for arm in [a for s,a in cases if s==0]:
        for p,name in enumerate(PAINTS):
            path = root/f'stocks-{panel}-{direction}'/f'{name}-{arm}'
            path.mkdir(parents=True,exist_ok=True)
            for c in range(4):
                sl = slice(c*16, (c+1)*16)
                vals = [np.stack([cases[s,arm][i][sl,p] for s in (0,1)],axis=1) for i in range(3)]
                np.savez_compressed(path/f'cell-{c}.npz',ids=ids[sl],counts=vals[0],locations=vals[1],native=vals[2])
            memory_score(path,panel,root.parent)
            stats[f'{name}_{arm}'] = json.loads((path/'summary.json').read_text())
    (root/f'stocks-{panel}-{direction}-{tag}.json').write_text(json.dumps(stats,indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('test',choices=('branches','legacy','stock465','stock470','reverse470'))
    p.add_argument('--baseline', action='store_true')
    a = p.parse_args()
    tag = 'baseline' if a.baseline else 'final'
    if a.test in ('branches','legacy'):
        {'branches':branches,'legacy':legacy}[a.test](a.root,a.baseline,tag)
    else:
        stock_test(a.root,a.baseline,tag,int(a.test[-3:]),'reverse' if a.test=='reverse470' else 'forward')
