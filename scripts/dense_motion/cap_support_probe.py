"""Separate weak cap center predictions from the foreground mask used to place them."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from scipy.ndimage import label
from scipy.spatial.distance import cdist
from dense_motion.center_readout_score import locations
from dense_motion.connector_coat_data import painted_owners, label_graph
from dense_motion.marked_lift import render
from dense_motion.repaint_center_data import center
from dense_motion.visible_connector_pilot import coatings, model, networks, pairs_from_masks, Reject, seeded_masks, settings, window


def changed_masks(frame, empty, keep, marks):
    raw = (abs(frame.astype(np.int16)-empty).max(-1) > 10) & keep
    regions, _ = label(raw, np.ones((3, 3), bool))
    pix = np.argwhere(raw)
    if not len(marks) or not len(pix):
        return np.empty((0, *keep.shape), bool)
    dist = cdist(marks, pix)
    pick = dist.argmin(1)
    centers = np.unique(pix[pick[dist.min(1) <= 2]], axis=0)
    groups = regions[tuple(centers.T)]
    masks = []
    for group in np.unique(groups):
        pts = np.argwhere(regions == group)
        belongs = cdist(pts, centers[groups == group]).argmin(1)
        for index in np.unique(belongs):
            m = np.zeros_like(keep)
            m[tuple(pts[belongs == index].T)] = True
            masks.append(m)
    return np.array(masks, bool).reshape(-1, *keep.shape)


@torch.inference_mode()
def collect(root, c, panel):
    cal = json.loads((root.parent/'center-readout-481/thresholds.json').read_text())
    if panel == 484:
        known = np.load(root.parent/'marked-lift'/f'{c}.npz')['rows'].astype(int)
        known = known[known[:, 0] == panel]
    nets = []
    for s in (0, 1):
        det = networks(root.parent/'mixed-paint-lesson', s, False)[0]
        mark = model().eval()
        mark.load_state_dict(torch.load(root.parent/'repaint-centers/results'/f'{s}-varied-2000.pt', map_location='cpu', weights_only=True))
        nets.append((det, mark, cal[str(s)]['centroid']['threshold']))
    rows = []
    for rank in range(8 if panel == 484 else 16):
        n = 3+(rank//4+c)%2
        paint = settings(c+101, rank, n, panel == 487)
        for at in range(1000):
            ident = panel*1000000+c*200000+rank*1000+at
            coats = coatings(ident, c, rank, panel == 487)
            try:
                films = [render(ident, c, rank, n, paint, coat) for coat in coats]
                break
            except Reject:
                pass
        else:
            raise RuntimeError((c, rank))
        owners = []
        for q, (z, coat) in enumerate(zip(films, coats)):
            if panel == 487:
                owners.append(painted_owners(z, ident, c, rank, paint, coat))
            else:
                v = known[(known[:, 1] == ident) & (known[:, 2] == q)]
                owners.append(v[np.lexsort((v[:, 5], v[:, 4], v[:, 3])), 9].reshape(2, -1, n))
        owners = np.array(owners)
        for q, z in enumerate(films):
            frames = z['movies'].reshape(-1, 128, 128, 3)
            keep = window(z)
            points = [np.array([center(m) for m in masks]) for masks in z['track_masks'].reshape(-1, n, 128, 128)]
            reverse = dict(z, movies=z['movies'][:, ::-1].copy(), departures=z['end_departures'], cap_masks=z['track_masks'][:, -1])
            for s, (det, net, cut) in enumerate(nets):
                obs = torch.from_numpy(frames)
                heat = net(obs)[:, 0].sigmoid().numpy()
                learned = [locations(h, keep, 'centroid', cut) for h in heat]
                proposals = [[seeded_masks(f,z['empty'],keep,l,h,'centroid',cut) for f,l,h in zip(frames,det(obs).numpy(),heat)]]
                for marks in (learned, points):
                    proposals.append([changed_masks(f, z['empty'], keep, m) for f, m in zip(frames, marks)])
                for arm, ms in enumerate(proposals):
                    use = points if arm == 2 else learned
                    order = np.arange(len(ms)).reshape(-1, 5)[:, ::-1].ravel()
                    for d, (view, seq) in enumerate(((z, ms), (reverse, [ms[i] for i in order]))):
                        for w, (k, pairs, _, _, y, _, mask) in enumerate(pairs_from_masks(view, seq, return_masks=True)):
                            t = 5*w+4*d
                            ref = points[t]
                            caps = view['cap_masks'][w]
                            anchor = np.max(np.where(mask[:, ref[:, 0], ref[:, 1]], np.arange(k)[:, None], -1), axis=0, initial=-1)
                            near = (cdist(ref, use[t]).min(axis=1) <= 2).sum() if len(use[t]) else 0
                            truth = owners[q, d, w]
                            valid = (truth >= 0).all() and (owners[:, :, w] == truth).all() and len(np.unique(truth)) == len(view['departures'][w])
                            exact = valid and label_graph(k, np.asarray(pairs, int).reshape(-1, 2), y == 0, anchor, (mask[:, None] & caps).sum((2,3)), caps.sum((1,2)), truth)
                            rows.append([ident,s,q,arm,d,w,n,len(use[t]),near,(anchor>=0).sum(),k,exact])
        print(c,rank,ident,flush=True)
    np.savez_compressed(root/f'{c}.npz', rows=rows)


def score(root, panel):
    rows = np.concatenate([np.load(root/f'{c}.npz')['rows'] for c in range(4)])
    ids = np.unique(rows[:, 0]); count = len(ids)
    assert count == (32 if panel == 484 else 64)
    stats = {}; gates = {}; plots = {}
    boot = np.random.default_rng(panel+485).integers(count,size=(10000,count))
    for s,q in np.ndindex(2,2):
        arms = []
        for arm in range(3):
            layout = []
            for ident in ids:
                a = rows[(rows[:, 0] == ident)&(rows[:, 1] == s)&(rows[:, 2] == q)&(rows[:, 3] == arm)]
                layout.append([(a[:,8]==a[:,6]).all(),(a[:,9]==a[:,6]).all(),a[:,11].all()])
            arms.append(np.asarray(layout, float))
            stats[f'{s}_{q}_{arm}'] = np.mean(layout, 0).tolist()
        v = arms[1][:,2]-arms[0][:,2]
        plots[f'{s}_{q}'] = v
        stats[f'{s}_{q}_gain'] = [float(v.mean()),*np.quantile(v[boot].mean(1),[.025,.975]).tolist()]
    for s in (0,1):
        g = stats[f'{s}_1_gain']
        gates[s] = bool(g[0]>=.05 and (panel==484 or g[1]>0) and stats[f'{s}_0_gain'][0]>=-.05)
    (root/'final.json').write_text(json.dumps(dict(layouts=count,systems=stats,gates=gates),indent=2)+'\n')


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path);p.add_argument('panel',type=int,choices=(484,487));p.add_argument('--cell',type=int)
    a=p.parse_args()
    if a.cell is None:score(a.root,a.panel)
    else:collect(a.root,a.cell,a.panel)
