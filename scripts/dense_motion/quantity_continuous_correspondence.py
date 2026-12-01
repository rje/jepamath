"""Audit fixed-camera RGB tracking against the HO-Cap evaluator masks."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import yaml


def step(before, after, points, valid):
    output, status, _ = cv2.calcOpticalFlowPyrLK(before, after, points, None)
    return output, valid & status[:, 0].astype(bool)


def sequence(folder, camera):
    meta = yaml.safe_load((folder / 'meta.yaml').read_text())
    n = meta['num_frames']
    camera_dir = folder / camera
    nobj = len(meta['object_ids'])
    assert nobj == 4
    frame_ids = list(range(n))
    for prefix, ext in [('color', 'jpg'), ('label', 'npz')]:
        files = camera_dir.glob(f'{prefix}_*.{ext}')
        assert sorted(int(p.stem.split('_')[-1]) for p in files) == frame_ids
    rows = []
    visible = []
    prev = None
    for t in frame_ids:
        frame = cv2.imread(str(camera_dir / f'color_{t:06}.jpg'), cv2.IMREAD_GRAYSCALE)
        with np.load(camera_dir / f'label_{t:06}.npz') as labels:
            mask = labels['seg_mask']
            positions = labels['obj_poses'][:, :3, 3]
        assert mask.shape == frame.shape and positions.shape == (4, 3)
        assert np.isfinite(positions).all() and (positions[:, 2] > 0).all()
        sizes = np.bincount(mask.ravel(), minlength=7)
        assert len(sizes) == 7
        visible.append([int((sizes[1:5] > 0).sum()), int(sizes[5:].sum())])
        if prev is not None and active:
            tracked, ok = step(prev, frame, tracked, ok)
        if t % 30 == 0:
            if prev is not None and active:
                jump, jump_ok = step(first_frame, frame, start, np.ones(len(active), bool))
                for j, obj in enumerate(active):
                    if sizes[obj] < 100:
                        continue
                    motion = np.linalg.norm(positions[obj-1] - first_positions[obj-1])
                    row = dict(t=t, obj=obj, moved_cm=round(100 * float(motion), 3))
                    for name, pts, valid in [('fixed', start, [True]*len(active)),
                                              ('sparse', jump, jump_ok), ('dense', tracked, ok)]:
                        x, y = np.rint(pts[j, 0]).astype(int)
                        row[name] = bool(valid[j] and 0 <= x < mask.shape[1]
                                         and 0 <= y < mask.shape[0] and mask[y, x] == obj)
                    rows.append(row)
            active = [i for i in range(1, 5) if sizes[i] >= 100]
            points = []
            for obj in active:
                dist = cv2.distanceTransform((mask == obj).astype('uint8'), cv2.DIST_L2, 5)
                y, x = np.unravel_index(dist.argmax(), dist.shape)
                points.append([x, y])
            start = np.array(points, dtype='float32').reshape(-1, 1, 2)
            tracked = start.copy()
            ok = np.ones(len(active), bool)
            first_frame, first_positions = frame, positions
        prev = frame
    v = np.asarray(visible)
    return dict(sequence=folder.name, camera=camera, frames=n, roster=meta['object_ids'],
                visible_hist=np.bincount(v[:, 0], minlength=5).tolist(),
                hand_visible=int((v[:, 1] > 0).sum()), rows=rows)


if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('dataset', type=Path)
    a.add_argument('output', type=Path)
    args = a.parse_args()
    cv2.setNumThreads(1)
    choices = json.loads((args.dataset / 'selected.json').read_text())
    scores = [sequence(args.dataset / name, camera) for name, camera in choices]
    args.output.write_text(json.dumps(scores, indent=2) + '\n')
