"""Cache detected visual sets for a closed-stock cross-movie transfer lesson."""

import argparse
from pathlib import Path
import numpy as np
import torch
from appearance.frames import view
from instance_discovery.detect import frame_grid
from inventory_static.model import read, sha
from palette_transfer.components import masks
from pixel_detail.completion_six import completed_regions
from pixel_detail.completion_data import load_detectors
from pixel_detail.completion_eval import load_head
from pixel_detail.local_contrast import contrast_channels
from set_comparison.train import region_features


def files(home, split):
    if split == "edit":
        root = home / "conservation-confirm/trace-input"
        lock = read(Path("scripts/visible_reservoir/edit-lock.json"))
        assert all(sha(root / k) == v for k, v in lock.items())
        return [
            (int(c), root / f"{sid}.npz", None)
            for c, _, _, sid in sorted(read(root / "rows.json"))
        ]
    root = (
        home / "visible-reservoir" / ("fit" if split == "fit" else "balanced-confirm")
    )
    return [
        (c, m.parent / f"{r['seed']}.npz", r["side_order"])
        for c, m in enumerate(sorted(root.glob("cell-*/manifest.json")))
        for r in read(m)["rows"]
    ]


@torch.inference_mode()
def scene_partitions(imgs, z, nets, final):
    enc, parent, heads = nets
    grid = frame_grid(view(imgs, "gray"), z, enc)
    logits = parent(grid)
    ch = contrast_channels(imgs, z, "cpu")
    pr = {k: h(logits, ch, k).sigmoid()[:, 0].numpy() for k, h in heads.items()}
    keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
    seen = []
    for i, img in enumerate(imgs):
        n, r = [masks((pr[k][i] >= 0.5) & keep, True) for k in ("neutral", "rgb")]
        seen.append(
            completed_regions(img, keep, pr["rgb"][i], n, r, {"appearance": final})[
                "appearance"
            ]
        )
    return grid, seen


def visual_sets(imgs, z, nets, final):
    grid, regions = scene_partitions(imgs, z, nets, final)
    return region_features(grid, regions)


@torch.inference_mode()
def run(home, root, s, split, cell):
    names = [v for v in files(home, split) if v[0] == cell]
    quota = {"fit": 512, "held": 32, "edit": 32}[split]
    assert len(names) == quota and len(set(f for _, f, _ in names)) == quota
    nets = load_detectors(home, s)
    final = load_head(home / "mask-completion/results", s, "appearance")
    vectors = []
    occupancy = []
    ids = []
    for _, f, order in names:
        with np.load(f) as z:
            if split == "edit":
                imgs = np.concatenate(
                    [z[k].reshape(-1, 128, 128, 3) for k in ("query", "bank")]
                )
            else:
                imgs = z["frames"].copy()
                side = (abs(imgs.astype(np.int16) - z["empty"]).max(-1) > 10)[
                    :, z["hopper"]
                ].sum(1) >= 8
                assert side.tolist() == order and side[:2].sum() == side[2:].sum() == 1
                occupancy.append(side)
                imgs[:, z["hopper"]] = np.median(z["empty"][z["ring"]], axis=0).astype(
                    np.uint8
                )
            vectors.extend(visual_sets(imgs, z, nets, final))
            ids.append(int(f.stem))
    counts = np.asarray([len(v) for v in vectors])
    dest = root / split
    dest.mkdir(exist_ok=True, parents=True)
    # Store lossless descriptors and their ragged offsets. No object-count metadata labels.
    values = dict(
        features=torch.cat(vectors).numpy(), lengths=counts.reshape(quota, -1), ids=ids
    )
    if occupancy:
        values["occupancy"] = np.stack(occupancy)
    np.savez_compressed(dest / f"{s}-{cell}.npz", **values)
    print(split, s, cell, quota, counts.min(), counts.max(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("home", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("s", type=int)
    p.add_argument("split", choices=("fit", "held", "edit"))
    p.add_argument("cell", type=int)
    run(**vars(p.parse_args()))
