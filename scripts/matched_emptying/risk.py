"""Compare risk of a missing object across measured geometry, contrast and distinct parent stocks."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from scipy.optimize import linear_sum_assignment

from inventory_static.model import read
from learned_contributions.evaluate import draws
from palette_transfer.components import masks
from pixel_detail.completion_data import load_detectors
from pixel_detail.completion_eval import load_head
from pixel_detail.transfer_sets import files, scene_partitions
from matched_emptying.coverage import metrics


def objects(truth, pred, im, empty):
    overlap = np.count_nonzero(pred[:, None] & truth[None], axis=(2, 3))
    iou = overlap / np.maximum(
        1, pred.sum((1, 2))[:, None] + truth.sum((1, 2))[None] - overlap
    )
    a, b = linear_sum_assignment(
        (min(iou.shape) + 1) * (iou >= 0.5) + iou, maximize=True
    )
    found = set(b[iou[a, b] >= 0.5])
    fg = truth.any(0)
    contrast = np.abs(im.astype(np.int16) - empty).max(-1)
    out = []
    for j, m in enumerate(truth):
        yy, xx = np.where(m)
        gap = float(distance_transform_edt(~(fg & ~m))[m].min())
        out.append(
            [
                j not in found,
                int(m.sum()),
                int(min(np.ptp(yy), np.ptp(xx)) + 1),
                gap,
                float(np.median(contrast[m])),
            ]
        )
    return out


def qualifications(data):
    values = [[], [], [], []]
    codes = []
    for pair in range(64):
        rows = [r for r in data if r["block"] == pair]
        d = np.asarray([a for r in rows for a in r["objects"]])
        miss = d[:, 0].astype(bool)
        for i, k in enumerate(
            [d[:, 1] <= 32, d[:, 2] <= 3, d[:, 3] <= 3, d[:, 4] <= 32]
        ):
            values[i].append([k.sum(), miss[k].sum(), (~k).sum(), miss[~k].sum()])
    idx = draws(4, 16, 355001)
    names = ["small", "thin", "near", "low_contrast"]

    def rates(n):
        a, b, c, d = n.T
        return (
            np.divide(b, a, out=np.full_like(b, np.nan, dtype=float), where=a != 0),
            np.divide(d, c, out=np.full_like(d, np.nan, dtype=float), where=c != 0),
        )

    out = {}
    for name, rows in zip(names, values):
        v = np.asarray(rows)
        n = v.sum(0)
        res = rates(v[idx].sum(1))
        p, q = rates(n[None])
        diff = res[0] - res[1]
        valid = diff[np.isfinite(diff)]
        out[name] = dict(
            objects=int(n[0]),
            misses=int(n[1]),
            total_misses=int(n[1] + n[3]),
            total=int(n[0] + n[2]),
            risk=float(p[0]) if n[0] else None,
            other_risk=float(q[0]) if n[2] else None,
            excess=(
                [float(p[0] - q[0]), *np.quantile(valid, [0.025, 0.975]).tolist()]
                if len(valid) and n[0] and n[2]
                else None
            ),
            finite_bootstraps=len(valid),
            fraction=float(n[1] / (n[1] + n[3])),
            affected_blocks=int((v[:, 1] > 0).sum()),
        )
    return out


@torch.inference_mode()
def run(root, mode, s):
    home = root.parent
    nets = load_detectors(home, s)
    head = load_head(home / "mask-completion/results", s, "appearance")
    data = []

    def score(ims, z, sid, block, disp):
        _, ps = scene_partitions(ims, z, nets, head)
        keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
        refs = [
            masks(m, False)
            for m in ((np.abs(ims.astype(np.int16) - z["empty"]).max(-1) > 10) & keep)
        ]
        ns = ([5, 6] * 2) if mode == "archive" else [4, 5]
        assert [len(t) for t in refs] == ns
        for j, (im, pr, tr) in enumerate(zip(ims, ps, refs, strict=True)):
            data.append(
                dict(
                    seed=sid,
                    block=block,
                    display=disp,
                    image=j,
                    objects=objects(tr, pr, im, z["empty"]),
                    coverage=metrics(pr, tr),
                )
            )

    if mode == "archive":
        for i, (_, f, _) in enumerate(files(home, "edit")):
            with np.load(f) as z:
                score(
                    z["query"][:, 1:].reshape(4, 128, 128, 3), z, int(f.stem), i // 2, 0
                )
    else:
        for b in sorted(root.glob("*/cell-*/manifest.json")):
            for row in read(b)["rows"]:
                sid = row["seed"]
                with np.load(b.parent / f"{sid}.npz") as z:
                    for j, ims in enumerate(z["frames"]):
                        score(ims, z, sid, int(sid), j)
    result = dict(records=data)
    if mode == "archive":
        result["groups"] = qualifications(data)
    else:
        ids = sorted({r["seed"] for r in data})
        result["parents"] = len(ids)
        result["images"] = len(data)
        result["incomplete"] = float(
            1
            - np.mean(
                [
                    np.mean(
                        [r["coverage"]["complete"] for r in data if r["seed"] == sid]
                    )
                    for sid in ids
                ]
            )
        )
        result["affected_parents"] = len(
            {r["seed"] for r in data if not r["coverage"]["complete"]}
        )
    (root / f"risk-{mode}-{s}.json").write_text(
        json.dumps(result, allow_nan=False) + "\n"
    )
    print({k: v for k, v in result.items() if k != "records"}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("mode", choices=("archive", "pilot"))
    p.add_argument("s", type=int)
    run(**vars(p.parse_args()))
