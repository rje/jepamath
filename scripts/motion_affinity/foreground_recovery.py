"""Separate missing instances from incomplete object support in a frozen affinity model."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from torch.nn.utils.rnn import pad_sequence

from appearance.frames import view
from instance_discovery.detect import frame_grid, match
from learned_contributions.evaluate import draws
from metric_geometry.score import squared_margin
from motion_affinity.data import label_map
from motion_affinity.features import edge_inputs
from motion_affinity.graph import components
from motion_affinity.score import collect, pictures
from motion_affinity.terminal_confirm import FrozenModels
from motion_grouping.analyze import describe
from palette_transfer.components import masks
from pixel_detail.transfer_sets import scene_partitions
from quantity_material.analyze import outcomes
from set_comparison.train import region_features


def graph(im, pred, truth, net):
    batches = list(edge_inputs(im, pred, truth))
    coords = [v[0] for v in batches]
    src = np.concatenate([ay * pred.shape[1] + ax for ay, ax, by, bx in coords])
    dst = np.concatenate([by * pred.shape[1] + bx for ay, ax, by, bx in coords])
    x = torch.from_numpy(np.concatenate([v[1] for v in batches]))
    selected = (net(x) >= 0).numpy()
    perfect = np.concatenate([v[2] for v in batches]) == 0
    return dict(
        visual=components(pred, src[selected], dst[selected]),
        perfect=components(pred, src[perfect], dst[perfect]),
    )


def repair(im, pred, regions, net):
    truth = label_map(regions)
    base = graph(im, pred, truth, net)
    retained = base["perfect"].any(0)
    seen = pred.copy()
    absent = pred.copy()
    sizes = []
    for j, region in enumerate(regions):
        old = region & (pred > 0)
        new = region & ~old
        if (region & retained).any():
            if new.any():
                nearest = distance_transform_edt(
                    ~old, return_distances=False, return_indices=True
                )
                seen[new] = pred[tuple(nearest[:, new])]
        else:
            absent[new] = pred.max() + 1 + j
            sizes.append(int(region.sum()))
    both = np.where(seen != pred, seen, absent)
    parts = {}
    for k, x in (("base", pred), ("seen", seen), ("absent", absent), ("both", both)):
        value = base if np.array_equal(x, pred) else graph(im, x, truth, net)
        for mode, v in value.items():
            parts[mode + "_" + k] = v
    # The verified connected components are all at least eight pixels.
    assert np.array_equal(label_map(parts["perfect_both"]) > 0, truth > 0)
    assert len(parts["perfect_both"]) == len(regions)
    parts["verified"] = regions
    return parts, sizes


@torch.inference_mode()
def cache(root, c):
    models = FrozenModels(root.parent)
    ids = []
    data = {}
    sizes = []
    per_image = []
    for sid, own, ims, z in pictures(root.parent, c, "edit"):
        ids.append(sid)
        grid, regs = scene_partitions(ims, z, models.nets[own], models.det[own])
        alt = frame_grid(view(ims, "gray"), z, models.nets[1 - own][0])
        keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
        truth = [
            masks(v, False)
            for v in ((np.abs(ims.astype(np.int16) - z["empty"]).max(-1) > 10) & keep)
        ]
        groups = []
        for im, p, t in zip(ims, regs, truth, strict=True):
            parts, missing = repair(im, label_map(p), t, models.gates[own]["visual"])
            sizes.extend(missing)
            per_image.append((len(t), len(missing)))
            groups.append(parts)
        for arm in groups[0]:
            ms = [d[arm] for d in groups]
            data.setdefault(arm, []).append(
                [
                    len(m) == len(t) and match(m, t) == len(t)
                    for m, t in zip(ms, truth, strict=True)
                ]
            )
            for s, g in ((own, grid), (1 - own, alt)):
                vec = region_features(g, ms)
                x = pad_sequence(vec, batch_first=True)
                valid = (
                    torch.arange(x.shape[1])
                    < torch.tensor([len(v) for v in vec])[:, None]
                )
                data.setdefault(f"{s}_{arm}", []).append(
                    models.heads[s](x, valid).double().numpy()
                )
    np.savez_compressed(
        root / f"edit-{c}.npz",
        ids=ids,
        per_image=per_image,
        sizes=np.asarray(sizes, int),
        **data,
    )


def run(root):
    data = collect(root, "edit")
    trace = collect(root.parent / "affinity-trace", "edit")
    assert np.array_equal(data["ids"], trace["ids"])
    rd = draws(4, 16, 302761)

    def stat(x):
        return describe(x.reshape(64, -1).mean(1), rd)

    metrics = {}
    for s in (0, 1):
        out = metrics[s] = {}
        for mode in ("visual", "perfect"):
            for intervention in ("base", "seen", "absent", "both"):
                arm = mode + "_" + intervention
                e = data[f"{s}_{arm}"]
                if intervention == "base":
                    np.testing.assert_allclose(
                        e, trace[f"{s}_{mode}"], rtol=1e-5, atol=2e-6
                    )
                if arm == "perfect_both":
                    np.testing.assert_allclose(
                        e, data[f"{s}_verified"], rtol=1e-5, atol=2e-6
                    )
                v = torch.from_numpy(e)
                m = squared_margin(
                    v[:, :6].reshape(128, 2, 3, 1),
                    v[np.arange(128) ^ 1, 6:].reshape(128, 5, 2, 1),
                ).numpy()
                rates = outcomes(m)
                if intervention == "base":
                    anchor = rates["both"]
                out[arm] = dict(
                    complete=stat(data[arm]),
                    both=stat(rates["both"]),
                    gain=stat(rates["both"] - anchor),
                    enlarged=stat(rates["enlarged_five"]),
                    added=stat(rates["added_six"]),
                )
    n, m = data["per_image"].T
    result = dict(
        systems=metrics,
        images=len(n),
        objects=int(n.sum()),
        missing=int(m.sum()),
        images_missing=int((m > 0).sum()),
        missing_pixel_size=(
            np.quantile(data["sizes"], [0.1, 0.5, 0.9]).tolist() if m.sum() else []
        ),
    )
    (root / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print({k: [(a, v["both"][0]) for a, v in d.items()] for k, d in metrics.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--cell", type=int)
    args = p.parse_args()
    if args.cell is None:
        run(args.root)
    else:
        cache(args.root, args.cell)
