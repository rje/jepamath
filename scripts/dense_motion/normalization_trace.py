"""Counterfactual per-image GroupNorm moments on paired empty and occupied views."""

import argparse
from pathlib import Path
import json

import numpy as np
import torch
from torch import nn
from dense_motion.evaluate import load, partition
from dense_motion.profile_transfer import matched
from inventory_static.model import read
from learned_contributions.evaluate import draws
from motion_grouping.analyze import describe


def record(net, image):
    moments = {}
    handles = []

    def capture(layer, args):
        x = args[0]
        v, m = torch.var_mean(
            x.reshape(x.size(0), layer.num_groups, -1),
            dim=2,
            unbiased=False,
            keepdim=True,
        )
        moments[layer] = (m, torch.rsqrt(v + layer.eps))

    try:
        for layer in net.modules():
            if isinstance(layer, nn.GroupNorm):
                handles.append(layer.register_forward_pre_hook(capture))
        native = net(image)
    finally:
        for handle in handles:
            handle.remove()
    return native, moments


def replay(net, image, moments):
    handles = []

    def override(layer, args, native):
        x = args[0]
        m, inv = moments[layer]
        y = ((x.reshape(x.size(0), layer.num_groups, -1) - m) * inv).reshape_as(x)
        return y * layer.weight[None, :, None, None] + layer.bias[None, :, None, None]

    try:
        for layer in moments:
            handles.append(layer.register_forward_hook(override))
        return net(image)
    finally:
        for handle in handles:
            handle.remove()


def stats(logits, truth):
    p = partition(logits[0].numpy(), np.ones((128, 128), bool))[0]
    hit = int(matched(p, truth).sum()) if len(truth) and len(p) else 0
    return [int(hit == len(truth) == len(p)), len(p), len(p) - hit, len(truth) - hit]


@torch.inference_mode()
def cache(root, c):
    folder = root.parent / "two-trays" / f"cell-{c}"
    rows = read(folder / "manifest.json")["rows"]
    data = {}
    for s in (0, 1):
        net = load(root.parent / "background-motion", s, "full_close")
        for row in rows:
            with np.load(folder / f"{row['seed']}.npz") as z:
                empty = torch.from_numpy(z["empty"][None])
                occ = torch.from_numpy(z["frames"][:1])
                tr = [np.empty((0, 128, 128), bool), z["truth"][0]]
                native = [record(net, x) for x in (empty, occ)]
                for k, x in enumerate((empty, occ)):
                    expected, m = native[k]
                    own = replay(net, x, m)
                    donor = replay(net, x, native[1 - k][1])
                    values = [stats(q, tr[k]) for q in (expected, own, donor)]
                    data.setdefault(f"{s}_{k}", []).append(values)
                    data.setdefault(f"{s}_{k}_error", []).append(
                        float((expected - own).abs().max())
                    )
    np.savez_compressed(root / f"cell-{c}.npz", **data)


def summarize(root):
    rd = draws(4, 20, 374119)
    result = {}
    for s in (0, 1):
        out = result[s] = {}
        for k, name in enumerate(("empty", "occupied")):
            records = []
            errs = []
            for c in range(4):
                with np.load(root / f"cell-{c}.npz") as z:
                    records.append(z[f"{s}_{k}"])
                    errs.extend(z[f"{s}_{k}_error"].tolist())
            a = np.concatenate(records)
            out[name] = dest = dict(
                max_replay_error=max(errs),
                replay_disagreements=int(np.any(a[:, 0] != a[:, 1], axis=1).sum()),
            )
            for j, label in enumerate(("native", "replay", "other_frame")):
                dest[label] = {
                    key: describe(a[:, j, i], rd)
                    for i, key in enumerate(
                        ("complete", "predicted_count", "extras", "missed")
                    )
                }
            diff = a[:, 2, 0] - a[:, 1, 0]
            dest["change"] = describe(diff, rd)
            dest["rescued"] = int((diff > 0).sum())
            dest["harmed"] = int((diff < 0).sum())
    (root / "summary.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--cell", type=int)
    a = p.parse_args()
    if a.cell is None:
        summarize(a.root)
    else:
        cache(a.root, a.cell)
