"""Audit foreground support and false groups on the two frozen dense detectors."""

import argparse, json
from pathlib import Path
import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from scipy.optimize import linear_sum_assignment
from dense_motion.data import window
from dense_motion.evaluate import examples, load, partition
from dense_motion.profile_transfer import elongation


@torch.inference_mode()
def cache(root, c, arm="supp"):
    models = [load(root, s, arm) for s in (0, 1)]
    objects = []
    scenes = []
    for sid, owner, ims, z, truth in examples(root.parent, c, "edit"):
        keep = window(z)
        attrs = []
        for t in truth:
            attrs.append(
                [
                    [
                        p.sum(),
                        elongation(p),
                        distance_transform_edt(~np.delete(t, k, axis=0).any(0))[
                            p
                        ].min(),
                    ]
                    for k, p in enumerate(t)
                ]
            )
        for s, h in enumerate(models):
            blank = partition(h(torch.from_numpy(z["empty"][None])).numpy()[0], keep)[0]
            for j, (pred, t) in enumerate(
                zip(h(torch.from_numpy(ims)).numpy(), truth, strict=True)
            ):
                fg = (pred[0] >= 0) & keep
                ms = partition(pred, keep)[0]
                area = t.sum((1, 2))
                a = ms.reshape(len(ms), keep.size).astype(float)
                b = t.reshape(len(t), -1).astype(float)
                ov = a @ b.T
                iou = ov / (a.sum(1)[:, None] + area - ov)
                i, k = linear_sum_assignment(
                    -((iou >= 0.5) * (min(iou.shape) + 1) + iou)
                )
                hit = np.zeros(len(t), bool)
                used = np.zeros(len(ms), bool)
                yes = iou[i, k] >= 0.5
                hit[k[yes]] = True
                used[i[yes]] = True
                other = ~used
                back = (ov.sum(1) < 0.1 * a.sum(1)) & other
                nblank = (
                    (ms[back] & blank.any(0)).sum((1, 2))
                    if back.any()
                    else np.array([])
                )
                scenes.append(
                    [
                        s,
                        sid,
                        j,
                        len(t),
                        len(ms),
                        hit.sum(),
                        other.sum(),
                        back.sum(),
                        len(blank),
                        (nblank > 0.5 * ms[back].sum((1, 2))).sum(),
                    ]
                )
                cover = (t & fg).sum((1, 2))
                objects.extend(
                    [
                        [s, sid, j, k, *props, int(hit[k]), cover[k]]
                        for k, props in enumerate(attrs[j])
                    ]
                )
    np.savez_compressed(root / f"trace-{c}.npz", scenes=scenes, objects=objects)


def run(root):
    out = {}
    for s in (0, 1):
        cells = []
        for c in range(4):
            with np.load(root / f"trace-{c}.npz") as z:
                a = z["scenes"]
                b = z["objects"]
                cells.append((a[a[:, 0] == s], b[b[:, 0] == s]))
        for label, (a, b) in [(str(c), d) for c, d in enumerate(cells)] + [
            ("all", tuple(np.concatenate(v) for v in zip(*cells, strict=True)))
        ]:
            hit = b[:, 7] > 0
            miss = ~hit

            def stats(ix):
                return (
                    dict(
                        n=int(ix.sum()),
                        area_median=float(np.median(b[ix, 4])),
                        elong_median=float(np.median(b[ix, 5])),
                        close=float((b[ix, 6] <= 3).mean()),
                    )
                    if ix.any()
                    else dict(n=0)
                )

            out[f"{s}_{label}"] = dict(
                images=len(a),
                objects=len(b),
                misses=int(miss.sum()),
                too_little_support=int((miss & (b[:, 8] < 8)).sum()),
                unmatched=int(a[:, 6].sum()),
                background=int(a[:, 7].sum()),
                blank_reproduces=int(a[:, 9].sum()),
                blank_images=int((a[::16, 8] > 0).sum()),
                blank_trials=len(a[::16]),
                missed=stats(miss),
                matched=stats(hit),
            )
    (root / "seed-trace.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--cell", type=int)
    p.add_argument("--arm", default="supp")
    a = p.parse_args()
    if a.cell is None:
        run(a.root)
    else:
        cache(a.root, a.cell, a.arm)
