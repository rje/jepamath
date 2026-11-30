"""Evaluate the extent of regions proposed from visual evidence on held-out paths."""

import argparse
import json
from pathlib import Path
import numpy as np
import torch
from scipy.ndimage import binary_dilation, label
from palette_transfer.components import CONNECT
from pixel_detail.completion_train import CompletionHead


def anchored(pred, seed):
    parts, n = label(pred, CONNECT)
    if not n:
        return np.zeros_like(seed)
    overlaps = np.bincount(parts[seed], minlength=n + 1)[1:]
    if not overlaps.max():
        return np.zeros_like(seed)
    return parts == 1 + int(overlaps.argmax())


def load_head(root, seed, mode):
    ck = torch.load(
        root / f"completion-{seed}-{mode}.pt", map_location="cpu", weights_only=True
    )
    assert ck["seed"] == seed and ck["mode"] == mode and ck["steps"] == 1200
    model = CompletionHead().eval()
    model.load_state_dict(ck["model"])
    return model


def grouped(rows, outcomes, ix):
    ids = rows[ix, 0]
    if not len(ids):
        return dict(layouts=0, crops=0, rate=None)
    mean = np.mean([outcomes[ix][ids == k].mean() for k in np.unique(ids)])
    return dict(layouts=len(np.unique(ids)), crops=len(ids), rate=float(mean))


@torch.inference_mode()
def run(root):
    summary = {}
    for s in (0, 1):
        with np.load(root / "bundle" / f"pilot-{s}.npz") as z:
            x, truth, rows = z["x"], z["y"], z["rows"]
        with np.load(root / "bundle" / f"fit-{s}.npz") as z:
            assert not set(rows[:, 0]) & set(z["rows"][:, 0])
        seed = x[:, -1] > 0
        predictions = dict(
            frozen=seed,
            dilation=np.stack([binary_dilation(p, structure=CONNECT) for p in seed]),
        )
        for mode in ("geometry", "appearance"):
            head = load_head(root / "results", s, mode)
            scores = torch.cat(
                [head(chunk, mode) for chunk in torch.from_numpy(x).split(128)]
            ).numpy()
            predictions[mode] = np.stack(
                [anchored(p >= 0, q) for p, q in zip(scores, seed, strict=True)]
            )
        systems = {}
        eligible = rows[:, 4] == 1
        for k, pred in predictions.items():
            area = pred.sum((1, 2))
            overlaps = (pred & truth).sum((1, 2)) / np.maximum(
                1, (pred | truth).sum((1, 2))
            )
            hit = (area >= 8) & (overlaps >= 0.5)
            systems[k] = dict(
                partial=grouped(rows, hit, eligible & (rows[:, 3] == 1)),
                intact=grouped(
                    rows, hit, eligible & (rows[:, 2] >= 0) & (rows[:, 3] == 0)
                ),
                background_add=grouped(rows, area >= 8, eligible & (rows[:, 2] < 0)),
            )
        a = systems["appearance"]["partial"]
        summary[s] = dict(
            systems=systems,
            advance=a["layouts"] >= 5
            and a["rate"] - systems["frozen"]["partial"]["rate"] >= 0.10,
        )
        print(s, json.dumps(summary[s]), flush=True)
    (root / "pilot-summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    run(**vars(p.parse_args()))
