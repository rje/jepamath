"""Pair ordinary film crops across two connector coats using physical mark-and-lift observations."""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from dense_motion.assembly_score import components
from dense_motion.marked_lift import PIGMENTS, diff, render
from dense_motion.repaint_center_data import center
from dense_motion.visible_connector_pilot import (
    Reject, appearance, coatings, model, networks, pairs_from_masks, queries,
    seeded_masks, settings, spans, window,
)

SLOTS = {483: 8, 484: 8, 485: 24, 486: 16, 489: 24}


def painted_owners(z, ident, c, rank, paint, coat, render_film=render):
    views = (z['departures'], z['end_departures'])
    owners = np.full((2, len(z['movies']), len(paint)), -1, int)
    for i in range(len(paint)):
        edits = []
        for pigment in PIGMENTS:
            other = paint.copy()
            other[i] = pigment
            edits.append(render_film(ident, c, rank, len(paint), other, coat, True))
        for d, post in enumerate(('departures', 'end_departures')):
            for w, after in enumerate(views[d]):
                before = z['movies'][w, 4*d]
                mark = np.logical_or.reduce([diff(e['movies'][w, 4*d], before) for e in edits])
                kept = np.logical_or.reduce([diff(e[post][w], after) for e in edits])
                fraction = (kept & mark).sum((1, 2)) / max(mark.sum(), 1)
                gone = fraction <= .10
                if mark.sum() >= 12 and gone.sum() == 1 and np.all(gone | (fraction >= .90)):
                    owners[d, w, i] = gone.argmax()
    return owners


def label_graph(n, pairs, join, anchor, overlap, area, truth):
    if np.any(anchor < 0) or np.any(truth < 0):
        return False
    group = components(n, pairs[join])[1]
    hit = (group[anchor, None] == group) @ overlap >= .5*area
    return np.array_equal(hit, truth[:, None] == truth)


def read_record(record, caps, truth, app):
    n, pairs, _, pics, y, _, masks = record
    pairs = np.asarray(pairs, int).reshape(-1, 2)
    pics = np.asarray(pics, np.uint8).reshape(-1, 6, 16, 24)
    ys, xs = np.array([center(cap) for cap in caps]).T
    anchor = np.max(np.where(masks[:, ys, xs], np.arange(n)[:, None], -1), axis=0, initial=-1)
    area = caps.sum((1, 2))
    overlap = (masks[:, None] & caps).sum((2, 3))
    match = (2*overlap >= area) & (2*overlap >= masks.sum((1, 2))[:, None])
    owner = np.where(match.sum(1) == 1, match.argmax(1), -1)
    pred = appearance(app, pics, 'full') >= .5 if len(pics) else np.array([], bool)
    path = [not spans(im) for im in (abs(pics[:, :3].astype(np.int16)-pics[:, 3:]).max(1) > 10)]
    valid = {}
    for i, (a, b) in enumerate(pairs):
        u, v = sorted(owner[[a, b]])
        if u < 0 or u == v or min(truth[[u, v]]) < 0:
            continue
        key = int(u), int(v)
        valid[key] = None if key in valid else (i, int(truth[u] != truth[v]), y[i], pred[i], path[i])
    meta = dict(pair=pairs, x=pics, y=y, anchor=anchor, ov=overlap, area=area, truth=truth)
    exact = [label_graph(n, pairs, join, anchor, overlap, area, truth) for join in (y == 0, ~pred)]
    return {k: v for k, v in valid.items() if v is not None}, meta, exact


@torch.inference_mode()
def collect(root, panel, c):
    root.mkdir(parents=True, exist_ok=True)
    home = root.parent
    cuts = json.loads((home/'center-readout-481/thresholds.json').read_text())
    nets = []
    for s in (0, 1):
        det, _, apps = networks(home/'mixed-paint-lesson', s, False)
        mark = model().eval()
        mark.load_state_dict(torch.load(home/'repaint-centers/results'/f'{s}-varied-2000.pt', map_location='cpu', weights_only=True))
        nets.append((det, apps['start'], mark, cuts[str(s)]['centroid']['threshold']))
    old = None
    if panel in (483, 484):
        rows = np.load(home/'marked-lift'/f'{c}.npz')['rows']
        old = rows[rows[:, 0] == panel].astype(int)
    ids, worlds, paired = [], [], []
    patches = [[], []]
    bad = Counter()
    audit = Counter()
    for rank in range(SLOTS[panel]):
        n = 3 + (rank//4+c)%2
        paint = settings(c+101, rank, n, panel == 486)
        for attempt in range(1000):
            ident = panel*1000000+c*200000+rank*1000+attempt
            coats = coatings(ident, c, rank, panel == 486)
            try:
                films = [render(ident, c, rank, n, paint, coat) for coat in coats]
                break
            except Reject as e:
                bad[str(e)] += 1
        else:
            raise ValueError((panel, c, rank, bad))
        ids.append(ident)
        ownership = []
        for q, (film, coat) in enumerate(zip(films, coats)):
            if old is None:
                owners = painted_owners(film, ident, c, rank, paint, coat)
            else:
                rows = old[(old[:, 1] == ident) & (old[:, 2] == q)]
                assert len(rows) == 2*len(film['movies'])*n
                owners = rows[np.lexsort((rows[:, 5], rows[:, 4], rows[:, 3])), 9].reshape(2, -1, n)
            ownership.append(owners)
        truth = np.array(ownership)
        agreement = (truth == truth[0, 0]).all((0, 1)) & (truth >= 0).all((0, 1))
        complete = [agreement[w].all() and len(set(truth[0, 0, w])) == len(films[0]['departures'][w]) for w in range(len(films[0]['movies']))]
        audit['complete_layouts'] += int(all(complete))
        witnesses = set()
        if panel == 489:
            for w, good in enumerate(complete):
                groups = truth[0, 0, w]
                if not good:
                    continue
                labels, sizes = np.unique(groups, return_counts=True)
                if sorted(sizes.tolist()) == [1]*(n-2)+[2]:
                    witnesses.add(tuple(np.flatnonzero(groups == labels[sizes == 2][0])))
            audit['fully_witnessed'] += int(len(witnesses) == n-1 and all(complete))
            parents = np.arange(n-1)
            if n == 4 and (rank+c)%2:
                parents[2] = 1
            audit['matches_constructed_graph'] += int(witnesses == {(p, j+1) for j, p in enumerate(parents)})
        bank, mapped = {}, {}
        for q, z in enumerate(films):
            frames = z['movies'].reshape(-1, 128, 128, 3)
            tensor = torch.from_numpy(frames)
            keep = window(z)
            reverse = dict(z, movies=z['movies'][:, ::-1].copy(), departures=z['end_departures'], cap_masks=z['track_masks'][:, -1])
            for s, (det, app, mark, cut) in enumerate(nets):
                probs = mark(tensor)[:, 0].sigmoid().numpy()
                if panel == 489:
                    from dense_motion.cap_support_probe import changed_masks, locations
                    masks = [changed_masks(pic, z['empty'], keep, locations(p, keep, 'centroid', cut)) for pic, p in zip(frames, probs)]
                else:
                    logits = det(tensor).numpy()
                    masks = [seeded_masks(pic, z['empty'], keep, l, p, 'centroid', cut) for pic, l, p in zip(frames, logits, probs, strict=True)]
                ix = np.arange(len(masks)).reshape(-1, 5)[:, ::-1].ravel()
                for d, (view, seq) in enumerate(((z, masks), (reverse, [masks[i] for i in ix]))):
                    for w, record in enumerate(pairs_from_masks(view, seq, return_masks=True)):
                        physical = np.where(agreement[w], truth[q, d, w], -1)
                        if s == 0:
                            try:
                                ref = queries(view, w)[1]
                                audit['strict_comparable'] += int((physical >= 0).sum())
                                audit['strict_agree'] += int((ref == physical).sum())
                            except Reject:
                                pass
                        valid, meta, exact = read_record(record, view['cap_masks'][w], physical, app)
                        worlds.append([ident, s, q, d, w, n, len(meta['x']), complete[w], *exact])
                        mapped[s, q, d, w] = valid, meta['x']
                        if panel == 486:
                            for k, v in meta.items():
                                bank[f'{s}_{q}_{d}_{w}_{k}'] = v
        for s in (0, 1):
            for d in (0, 1):
                for w in range(len(films[0]['movies'])):
                    left, lpic = mapped[s, 0, d, w]
                    right, rpic = mapped[s, 1, d, w]
                    for cap in sorted(left.keys() & right.keys()):
                        a, b = left[cap], right[cap]
                        assert a[1] == b[1]
                        if np.isfinite(a[2]) and np.isfinite(b[2]):
                            paired.append([ident, s, d, w, *cap, a[1], a[2], b[2], a[3], b[3], a[4], b[4]])
                            if panel == 489:
                                known = all(complete) and len(witnesses) == n-1
                                paired[-1].append(int(bool(a[1]) or cap not in witnesses) if known else -1)
                            if panel in (485, 486, 489):
                                patches[s].append(np.stack((lpic[a[0]], rpic[b[0]])))
        if bank:
            np.savez_compressed(root/f'scene-{ident}.npz', **bank)
        print(panel, c, rank, ident, flush=True)
    np.savez_compressed(root/f'{c}.npz', ids=ids, world=worlds, pairs=paired)
    if panel in (485, 486, 489):
        for s, pictures in enumerate(patches):
            np.savez_compressed(root/f'paired-{c}-{s}.npz', pictures=pictures)
    (root/f'audit-{c}.json').write_text(json.dumps(dict(ids=ids, rejected=bad, checks=audit)))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    p.add_argument('panel', type=int, choices=SLOTS)
    p.add_argument('cell', type=int)
    a = p.parse_args()
    collect(a.root, a.panel, a.cell)
