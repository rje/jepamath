"""Train a forecast with and without video-only reference contexts on identical paired futures."""

import argparse
import hashlib
import json
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from paired_future_train import STEPS, atomic_json, cache_dataset, score, train_arm


class ContextResidual(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.correction = nn.Sequential(
            nn.Linear(3 * dim, 32), nn.GELU(), nn.Linear(32, dim)
        )
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)

    def forward(self, x):
        return x[..., : self.dim] + self.correction(x[..., self.dim :])


def pack(x, still, pre, use_reference):
    dim = x.shape[-1]
    if use_reference:
        motion = F.layer_norm(x - still, (dim,))
        change = F.layer_norm(x - pre, (dim,))
    else:
        motion = change = torch.zeros_like(x)
    return torch.cat((x, F.layer_norm(x, (dim,)), motion, change), dim=-1)


def contexts(dataset, use_reference):
    result = {}
    for split, d in dataset.items():
        v = {k: d[k] for k in ("bank", "visible", "mask") if k in d}
        pre = d["preaction"]
        v["movie"] = pack(d["movie"], d["still"], pre, use_reference)
        if split != "fit":
            v["preaction"] = pack(pre, pre, pre, use_reference)
            v["still"] = pack(d["still"], d["still"], pre, use_reference)
            v["descent"] = pack(d["descent"], d["still_descent"], pre, use_reference)
        result[split] = v
    return result


def main(data, ref, out):
    path = data / "manifest.json"
    manifest = json.loads(path.read_text())
    rows = manifest["rows"]
    ids = [r["seed"] for r in rows]
    if (
        len(set(ids)) != 640
        or len(rows) != 640
        or sum(r["split"] == "fit" for r in rows) != 512
    ):
        raise ValueError("incomplete fit/test inventory")
    stamp = hashlib.sha256(path.read_bytes()).hexdigest()
    native = cache_dataset(data, ref, manifest, "cuda", reference_features=True)
    atomic_json(
        out / "untouched.json",
        dict(
            stamp=stamp,
            scenes={k: score(None, native[k]) for k in ("lit", "unshadowed")},
        ),
    )
    torch.set_float32_matmul_precision("high")
    schedule = torch.randint(
        512, (STEPS, 16), generator=torch.Generator().manual_seed(910251)
    ).cuda()
    for i, arm in enumerate(("ablation", "context")):
        packed = contexts(native, arm == "context")
        train_arm(
            arm,
            i,
            packed,
            schedule,
            out,
            stamp,
            head_factory=ContextResidual,
            contrast_loss=True,
        )
        del packed


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "reference", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    main(a.data, a.reference, a.out)
