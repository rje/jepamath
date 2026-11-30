"""Score both spacing conditions on untouched current detectors, paired by layout."""

import argparse, json
from pathlib import Path
import numpy as np
import torch
from inventory_static.model import read
from learned_contributions.departures import footprints
from learned_contributions.evaluate import draws
from matched_emptying.coverage import metrics
from motion_grouping.analyze import describe
from pixel_detail.completion_data import load_detectors
from pixel_detail.completion_eval import load_head
from pixel_detail.transfer_sets import scene_partitions


@torch.inference_mode()
def run(root, s):
    home = root.parent.parent
    nets = load_detectors(home, s)
    head = load_head(home / "mask-completion/results", s, "appearance")
    rows = []
    for folder in sorted(root.glob("cell-*")):
        for r in read(folder / "manifest.json")["rows"]:
            with np.load(folder / f"{r['seed']}.npz") as z:
                films = [z[k] for k in ("far", "near")]
                _, pr = scene_partitions(np.stack([f[0] for f in films]), z, nets, head)
                rows.append(
                    dict(
                        **r,
                        stocks=[
                            metrics(p, footprints(f))
                            for p, f in zip(pr, films, strict=True)
                        ],
                    )
                )
    c = np.array([[m["complete"] for m in r["stocks"]] for r in rows])
    dims = c.reshape(4, -1, 2).shape
    draw = draws(4, dims[1], 355372)
    st = lambda v: describe(v, draw)
    near_minus_far = st(c[:, 1] - c[:, 0])
    bad = int((c[:, 1] == 0).sum())
    out = dict(
        far=st(c[:, 0]),
        near=st(c[:, 1]),
        near_minus_far=near_minus_far,
        near_misses=bad,
        qualify=bad >= 8 and near_minus_far[0] <= -0.1 and near_minus_far[2] < 0,
        records=rows,
    )
    (root / f"detector-{s}.json").write_text(json.dumps(out, indent=2) + "\n")
    print({k: v for k, v in out.items() if k != "records"})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("s", type=int)
    run(**vars(p.parse_args()))
