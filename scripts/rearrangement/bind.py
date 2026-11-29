"""Freeze the four final readouts after replaying fit receipts for both parents."""

import hashlib
import json
from pathlib import Path
import os
import numpy as np
import torch
from paired_future_train import atomic_json
from parent_crosscheck import sha
from rearrangement.features import Comparison
from rearrangement.train import bound, schedule, MILESTONES
from rearrangement.qualify import ROOT


def bind(root=ROOT, prefix="plain"):
    _, pin = bound(root / "train/inputs", "train")
    out = root / "weights"
    out.mkdir(exist_ok=True)
    summary = {"fit": pin, "heads": {}}
    for i in (0, 1):
        parent = f"{prefix}{i}"
        results = root / f"s{i}/results"
        c = json.loads((results / "complete.json").read_text())
        draws, permutation = schedule(parent)
        digest = hashlib.sha256(
            draws.numpy().tobytes() + permutation.numpy().tobytes()
        ).hexdigest()
        if (c["manifest"], c["parent"], c["draws"]) != (pin, parent, digest) or c[
            "arms"
        ]["true"]["initial"] != c["arms"]["shuffled"]["initial"]:
            raise ValueError("Unmatched or incomplete parent fits")
        if prefix == "object":
            original = json.loads((ROOT / f"s{i}/results/complete.json").read_text())
            if original["draws"] != digest or any(
                original["arms"][a]["initial"] != c["arms"][a]["initial"]
                for a in ("true", "shuffled")
            ):
                raise ValueError(
                    "Readout initialization or sample stream differs from plain parent"
                )
        summary["heads"][parent] = {}
        for arm in ("true", "shuffled"):
            stamp = [pin, parent, arm, digest]
            cert = c["arms"][arm]
            curve = results / f"curve-{arm}.json"
            v = json.loads(curve.read_text())
            if (
                v["stamp"] != stamp
                or len(v["mean_loss_per_1000"]) != 100
                or not np.isfinite(v["mean_loss_per_1000"]).all()
                or sha(curve) != cert["curve"]
            ):
                raise ValueError("Bad fit trace")
            for step in MILESTONES:
                p = results / f"head-{arm}-{step:06}.pt"
                st = torch.load(p, map_location="cpu", weights_only=True)
                if (
                    st["stamp"] != stamp
                    or st["step"] != step
                    or sha(p) != cert["checkpoints"][str(step)]
                ):
                    raise ValueError("Unverified milestone")
                model = Comparison()
                model.load_state_dict(st["head"])
                if not all(t.isfinite().all() for t in model.parameters()):
                    raise ValueError("Invalid weight")
            dest = out / f"{parent}-{arm}.pt"
            if not dest.exists():
                os.link(p, dest)
            if sha(dest) != cert["checkpoints"]["100000"]:
                raise ValueError("Changed frozen head")
            summary["heads"][parent][arm] = sha(dest)
    atomic_json(out / "models.json", summary)
    atomic_json(
        (
            Path(__file__).with_name("models-identity.json")
            if prefix == "plain"
            else Path(__file__).parents[1] / "object_pretraining/models-identity.json"
        ),
        dict(manifest=sha(out / "models.json")),
    )
    print("Both parents' 12 milestones and four loss curves verified.")


if __name__ == "__main__":
    bind()
