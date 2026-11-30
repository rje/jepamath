"""Check mask learning on the fitting scenes and unseen motion-derived outlines."""

import argparse
import json
from pathlib import Path
import numpy as np
import torch
from dense_motion.evaluate import load, partition
from instance_discovery.detect import match


@torch.inference_mode()
def diagnose(root):
    out = {}
    for seed in (0, 1):
        for arm in ("wide", "supp"):
            net = load(root, seed, arm)
            for split, folder in (("fit", "upload"), ("held", "held")):
                rows = []
                for c in range(4):
                    with np.load(root / folder / f"{c}.npz") as z:
                        # All models see the same held views, including both members of the cylinder pair.
                        ix = z[arm] if split == "fit" else np.arange(len(z["sid"]))
                        ims, labels, keep, ids = (
                            z[k][ix] for k in ("im", "label", "keep", "sid")
                        )
                        for start in range(0, len(ix), 8):
                            logits = net(
                                torch.from_numpy(ims[start : start + 8])
                            ).numpy()
                            for j, v in enumerate(logits, start):
                                lab = labels[j]
                                pred, _ = partition(v, keep[j])
                                ref = (
                                    np.stack(
                                        [lab == k for k in range(1, lab.max() + 1)]
                                    )
                                    if lab.any()
                                    else np.empty((0, *lab.shape), bool)
                                )
                                hit = len(pred) == len(ref) and match(pred, ref) == len(
                                    ref
                                )
                                fg = (v[0] >= 0) & keep[j]
                                denom = (fg | (lab > 0)).sum()
                                rows.append(
                                    dict(
                                        sid=int(ids[j]),
                                        iou=(
                                            float((fg & (lab > 0)).sum() / denom)
                                            if denom
                                            else 1.0
                                        ),
                                        blank=not lab.any(),
                                        false=int(fg.sum()),
                                        complete=hit,
                                    )
                                )
                blanks = [r for r in rows if r["blank"]]
                objects = [r for r in rows if not r["blank"]]
                out[f"{seed}_{arm}_{split}"] = dict(
                    images=len(rows),
                    parents=len({r["sid"] for r in rows}),
                    occupied_mean_iou=float(np.mean([r["iou"] for r in objects])),
                    occupied_complete=float(np.mean([r["complete"] for r in objects])),
                    blank_images=len(blanks),
                    any_false_blank=float(np.mean([r["false"] > 0 for r in blanks])),
                    blank_retained=float(np.mean([not r["complete"] for r in blanks])),
                )
    (root / "mask-quality.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    diagnose(**vars(p.parse_args()))
