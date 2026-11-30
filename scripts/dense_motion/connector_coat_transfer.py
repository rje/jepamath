"""Evaluate single-frame and motion-veto grouping on the earlier blue four-cap scenes."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from dense_motion.center_proposal_transfer import BLUE, build_chain, model, networks, queries, scene, seeded_masks, window
from dense_motion.connector_coat_data import label_graph
from dense_motion.connector_coat_score import system, scores, bounds
from dense_motion.four_cap_transfer import pairs_from_masks, batch_scores


@torch.inference_mode()
def prepare(root, c):
    ids = json.loads((root.parent/'connector-contrast/bank'/f'audit-{c}.json').read_text())['ids']
    cal = json.loads((root.parent/'center-readout-481/thresholds.json').read_text())
    nets = []
    for s in (0, 1):
        det, mot, _ = networks(root.parent/'mixed-paint-lesson', s, False)
        mark = model().eval()
        mark.load_state_dict(torch.load(root.parent/'repaint-centers/results'/f'{s}-varied-2000.pt', weights_only=True, map_location='cpu'))
        nets.append((det, mot, mark, cal[str(s)]['centroid']['threshold']))
    for rank, ident in enumerate(ids):
        gray = .98 if np.dot(scene(ident, c).scene.box.color[:3], [.2126, .7152, .0722]) < .5 else .02
        bank = {}
        for t, q in np.ndindex(2, 2):
            z = build_chain(ident, c, rank, (.85, 1.15)[rank%2], bool(t), 4, graph='branch', nudge_scale=(.48, 1.)[(rank//2+c)%2],
                            paint_override=BLUE, cap_evidence=True, track_evidence=True, link_paint=(gray, gray, gray, 1.) if q else None)
            truth = [queries(z, w) for w in range(8)]
            frames = z['movies'].reshape(-1, 128, 128, 3)
            data = torch.from_numpy(frames)
            keep = window(z)
            for s, (det, mot, mark, cut) in enumerate(nets):
                native = [seeded_masks(frame, z['empty'], keep, l, p, 'centroid', cut)
                          for frame, l, p in zip(frames, det(data).numpy(), mark(data)[:, 0].sigmoid().numpy(), strict=True)]
                for prop, masks in enumerate((native, z['track_masks'].reshape(-1, 4, 128, 128))):
                    for w, (n, pairs, x, rgb, y, _, ms) in enumerate(pairs_from_masks(z, masks, return_masks=True)):
                        coords, owner, _ = truth[w]
                        caps = z['cap_masks'][w]
                        anchor = np.max(np.where(ms[:, coords[:, 0], coords[:, 1]], np.arange(n)[:, None], -1), axis=0, initial=-1)
                        obs = dict(pair=np.asarray(pairs, int).reshape(-1, 2), rgb=np.asarray(rgb, np.uint8).reshape(-1, 6, 16, 24),
                                   motion=(batch_scores(mot, np.array(x)) if pairs else []), anchor=anchor, truth=owner,
                                   area=caps.sum((1, 2)), ov=(ms[:, None] & caps).sum((2, 3)), y=y)
                        bank.update({f'{s}_{t}_{q}_{prop}_{w}_{k}': v for k, v in obs.items()})
        np.savez_compressed(root/f'{ident}.npz', **bank)
        print(c, rank, ident, flush=True)


def evaluate(root, s):
    files = sorted(root.glob('466*.npz'))
    assert len(files) == 64
    models = {a: system(root, s, a) for a in ('start', 'tray', 'varied')}
    hist = {}
    for file in files:
        with np.load(file) as z:
            for t, q, prop in np.ndindex(2, 2, 2):
                rows = [{k: z[f'{s}_{t}_{q}_{prop}_{w}_{k}'] for k in ('pair', 'rgb', 'motion', 'anchor', 'truth', 'area', 'ov', 'y')} for w in range(8)]
                raw = np.concatenate([r['rgb'] for r in rows])
                motion = np.concatenate([r['motion'] for r in rows]) < .5
                votes = {'removal': np.concatenate([r['y'] == 0 for r in rows]), 'motion': motion}
                for a, net in models.items():
                    app = scores(net, raw, 'full') < .5 if len(raw) else np.empty(0, bool)
                    votes[a] = app
                    votes[a+'_veto'] = app & motion
                for a, join in votes.items():
                    offset = 0
                    correct = []
                    for r in rows:
                        end = offset+len(r['pair'])
                        correct.append(label_graph(len(r['ov']), r['pair'], join[offset:end], r['anchor'], r['ov'], r['area'], r['truth']))
                        offset = end
                    hist.setdefault(f'{t}_{q}_{prop}_{a}', []).append(float(all(correct)))
    rd = np.random.default_rng(466485).integers(64, size=(10000, 64))
    out = {k: bounds(np.array(v), rd) for k, v in hist.items()}
    for prop, name in enumerate(('centroid', 'physical')):
        ref = json.loads((root.parent/'center-proposal-transfer'/f'{name}.json').read_text())['systems']
        for t, q in np.ndindex(2, 2):
            for k in ('motion', 'removal'):
                assert abs(out[f'{t}_{q}_{prop}_{k}'][0]-ref[f'{s}_{t}_{q}_{k}']['complete'][0]) < 1e-8
    (root/f'final-{s}.json').write_text(json.dumps(out, indent=2)+'\n')
    np.savez_compressed(root/f'layouts-{s}.npz', **hist)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--cell', type=int)
    g.add_argument('--seed', type=int)
    a = p.parse_args()
    prepare(a.root, a.cell) if a.cell is not None else evaluate(a.root, a.seed)
