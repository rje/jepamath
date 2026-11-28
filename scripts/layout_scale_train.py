"""Train the identical reference-context predictor with two sizes of a nested layout pool."""

import argparse
import hashlib
import json
from pathlib import Path
import torch
from context_future_train import ContextResidual, contexts
from paired_future_train import STEPS, atomic_json, cache_dataset, score, train_arm


def validate(rows):
    if len(rows) != 2304 or len({r["seed"] for r in rows}) != 2304:
        raise ValueError("incomplete or overlapping data")
    fit = [r for r in rows if r["split"] == "fit"]
    test = [r for r in rows if r["split"] == "test"]
    if len(fit) != 2048 or len(test) != 256:
        raise ValueError("unexpected split size")
    for i, row in enumerate(fit):
        if any(row[k] != fit[i % 512][k] for k in ("start", "hopper", "shadows")):
            raise ValueError("the matched draw has different geometry strata")


def main(data, ref, out):
    path = data / "manifest.json"
    manifest = json.loads(path.read_text())
    validate(manifest["rows"])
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
    packed = contexts(native, True)
    del native
    small_fit = {k: v[:512] for k, v in packed["fit"].items()}
    schedule = torch.randint(
        2048, (STEPS, 16), generator=torch.Generator().manual_seed(910251)
    ).cuda()
    for i, arm in enumerate(("small", "expanded")):
        sets = packed if i else {**packed, "fit": small_fit}
        train_arm(
            arm,
            i,
            sets,
            schedule if i else schedule % 512,
            out,
            stamp,
            head_factory=ContextResidual,
            contrast_loss=True,
            report_fit=small_fit,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "reference", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    main(a.data, a.reference, a.out)
