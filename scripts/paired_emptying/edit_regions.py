"""Attribute actual archived edit detection errors to the changed piece or a resident."""

import argparse, json
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from palette_transfer.components import masks
from inventory_static.model import read
from pixel_detail.transfer_sets import scene_partitions
from pixel_detail.completion_data import load_detectors
from pixel_detail.completion_eval import load_head


def classify(regs, refs):
    p = regs.reshape(len(regs), -1).astype(np.float32)
    t = refs.reshape(len(refs), -1).astype(np.float32)
    inter = p @ t.T
    iou = inter / np.maximum(1, p.sum(1)[:, None] + t.sum(1)[None] - inter)
    a, b = linear_sum_assignment(
        (iou >= 0.5) * (min(iou.shape) + 1) + iou, maximize=True
    )
    good = iou[a, b] >= 0.5
    missing = set(range(len(refs))) - set(b[good])
    extra = set(range(len(regs))) - set(a[good])

    def dims(mask):
        y, x = np.where(mask)
        return (
            int(mask.sum()),
            int(max(np.ptp(y) + 1, np.ptp(x) + 1)),
            int(min(np.ptp(y) + 1, np.ptp(x) + 1)),
        )

    miss = []
    for j in missing:
        area, length, width = dims(refs[j])
        hit = inter[:, j] > 0
        union = regs.any(0)
        cov = float((union & refs[j]).sum() / area)
        kind = (
            "no overlap"
            if not hit.any()
            else (
                "split across predictions"
                if hit.sum() > 1
                else (
                    "merged with neighbor"
                    if (inter[hit][0] > 0).sum() > 1
                    else "partial or expanded outline"
                )
            )
        )
        miss.append(
            dict(
                index=j,
                area=area,
                length=length,
                width=width,
                pixel_coverage=cov,
                kind=kind,
            )
        )
    false = []
    for j in extra:
        area, length, width = dims(regs[j])
        hit = inter[j] > 0
        kind = (
            "background only"
            if not hit.any()
            else "overlaps multiple objects" if hit.sum() > 1 else "overlaps one object"
        )
        false.append(dict(area=area, length=length, width=width, kind=kind))
    return dict(missing=miss, extra=false)


def run(root, s):
    home = root.parent
    src = home / "conservation-confirm/trace-input"
    nets = load_detectors(home, s)
    head = load_head(home / "mask-completion/results", s, "appearance")
    rows = sorted(read(src / "rows.json"))
    details = []
    counts = Counter()
    with np.load(home / "mask-completion/count-transfer" / f"seed-{s}.npz") as a:
        expected = a["completion_masks"]
    for ri, (cam, rank, fam, sid) in enumerate(rows):
        with np.load(src / f"{sid}.npz") as z:
            imgs = np.concatenate(
                [z[k].reshape(-1, 128, 128, 3) for k in ("query", "bank")]
            )
            keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
            _, regions = scene_partitions(imgs, z, nets, head)
            ref = [
                masks(f, False)
                for f in (
                    (np.abs(imgs[:6].astype(np.int16) - z["empty"]).max(-1) > 10) & keep
                )
            ]
            for j, k in ((1, "enlarged"), (2, "added"), (4, "enlarged"), (5, "added")):
                b = j - j % 3
                growth = ref[j].any(0) & ~ref[b].any(0)
                focal = (ref[j] & growth).any((1, 2))
                assert focal.sum() == 1
                item = classify(regions[j], ref[j])
                hits = len(ref[j]) - len(item["missing"])
                assert tuple(expected[ri, j]) == (len(regions[j]), hits)
                for f in item["missing"]:
                    role = "changed" if focal[f["index"]] else "resident"
                    counts[(k, role, f["kind"])] += 1
                    f["role"] = role
                for f in item["extra"]:
                    counts[(k, "extra", f["kind"])] += 1
                counts[(k, "scenes", "total")] += 1
                if not item["extra"] and not item["missing"]:
                    counts[(k, "scenes", "complete")] += 1
                details.append(
                    dict(
                        seed=sid,
                        construction=j // 3,
                        edit=k,
                        family=fam,
                        focal_area=int(ref[j][focal].sum()),
                        **item,
                    )
                )
    out = dict(
        counts={" / ".join(k): v for k, v in sorted(counts.items())}, records=details
    )
    (root / f"edit-regions-{s}.json").write_text(json.dumps(out, indent=2) + "\n")
    print(s, out["counts"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("s", type=int)
    run(**vars(p.parse_args()))
