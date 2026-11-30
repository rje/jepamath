"""Audit object proposals against video departures in area- and perimeter-matched stocks."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from inventory_static.model import read
from learned_contributions.departures import footprints
from pixel_detail.completion_data import load_detectors
from pixel_detail.completion_eval import load_head
from pixel_detail.transfer_sets import scene_partitions


def metrics(pred, truth):
    inter = np.count_nonzero(pred[:, None] & truth[None], axis=(2, 3))
    iou = inter / np.maximum(
        1, pred.sum((1, 2))[:, None] + truth.sum((1, 2))[None] - inter
    )
    ix, jx = linear_sum_assignment(
        (min(iou.shape) + 1) * (iou >= 0.5) + iou, maximize=True
    )
    matches = int((iou[ix, jx] >= 0.5).sum())
    return dict(
        n=len(truth),
        pred=len(pred),
        matches=matches,
        complete=int(matches == len(truth) == len(pred)),
        missed=len(truth) - matches,
        false_regions=len(pred) - matches,
        no_contact=int((inter.sum(0) == 0).sum()),
        background=int((inter.sum(1) == 0).sum()),
        split=int(((inter > 0).sum(0) > 1).sum()),
        merge=int(((inter > 0).sum(1) > 1).sum()),
    )


@torch.inference_mode()
def run(root, s):
    home = root.parent
    nets = load_detectors(home, s)
    head = load_head(home / "mask-completion/results", s, "appearance")
    records = []
    for book in sorted((root / "replay").glob("*/cell-*/audit.json")):
        for row in read(book)["rows"]:
            with np.load(book.parent / row["file"]) as z:
                keys = sorted((k for k in z.files if k.isdigit()), key=int) or [
                    "three",
                    "four",
                ]
                fs = [z[k] for k in keys]
                assert len(fs) == 2
                _, ps = scene_partitions(np.stack([f[0] for f in fs]), z, nets, head)
                records.append(
                    dict(
                        seed=row["seed"],
                        display=row["display"],
                        family=book.parent.parent.name,
                        stocks=[
                            metrics(p, footprints(f))
                            for p, f in zip(ps, fs, strict=True)
                        ],
                    )
                )
    parents = sorted({r["seed"] for r in records})

    def rate(key, n, subset):
        return float(
            np.mean(
                [
                    np.mean([r["stocks"][n][key] for r in subset if r["seed"] == sid])
                    for sid in sorted({r["seed"] for r in subset})
                ]
            )
        )

    fields = records[0]["stocks"][0]
    groups = {
        fam: [
            {
                k: rate(
                    k, n, [r for r in records if fam == "all" or r["family"] == fam]
                )
                for k in fields
            }
            for n in (0, 1)
        ]
        for fam in ("all", "dominant", "dispersed")
    }
    failed = len(
        {r["seed"] for r in records if not all(p["complete"] for p in r["stocks"])}
    )
    incomplete = 1 - np.mean([r["complete"] for r in groups["all"]])
    res = dict(
        parents=len(parents),
        displays=len(records),
        affected_parents=failed,
        incomplete=float(incomplete),
        qualify=bool(incomplete >= 0.15 and failed >= 8),
        groups=groups,
        records=records,
    )
    (root / f"coverage-{s}.json").write_text(json.dumps(res, indent=2) + "\n")
    print(s, len(parents), len(records), failed, incomplete, res["qualify"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("s", type=int)
    run(**vars(p.parse_args()))
