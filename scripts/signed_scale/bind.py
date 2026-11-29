"""Bind both training populations and every registered milestone for the final evaluation."""

import os
from pathlib import Path
import math
import torch
from signed_scale.prepare import ROOT, SOURCE, HERE, read
from signed_visual.forecast import VisualUpdate
from parent_crosscheck import sha
from paired_future_train import atomic_json
import hashlib


def bind():
    out = ROOT / "weights"
    out.mkdir(exist_ok=True)
    source_manifest = read(SOURCE / "payload/manifest.json")
    cert = {k: source_manifest[k] for k in ("parents", "anchors", "rest")}
    cert["checkpoints"] = {}

    def link(p, name):
        if not (out / name).exists():
            os.link(p, out / name)
        if sha(out / name) != sha(p):
            raise ValueError("Stale inference weight")

    for i, parent in enumerate(("plain0", "plain1")):
        for role, key in (("anchor", "anchors"), ("rest", "rest")):
            p = SOURCE / "payload" / f"{parent}-{role}.pt"
            if sha(p) != cert[key][parent]["sha256"]:
                raise ValueError("Wrong static weight")
            link(p, p.name)
        cert["checkpoints"][parent] = {}
        for name, root, pin in (
            ("original", SOURCE, HERE.parent / "signed_visual/fit-identity.json"),
            ("expanded", ROOT, HERE / "fit-identity.json"),
        ):
            digest = read(pin)["manifest"]
            stamp = hashlib.sha256((digest + parent).encode()).hexdigest()
            d = root / f"s{i}/results"
            finish = read(d / "complete.json")
            if (finish["manifest"], finish["parent"], finish["stamp"]) != (
                digest,
                parent,
                stamp,
            ) or finish["arms"]["true"]["initial"] != finish["arms"]["swapped"][
                "initial"
            ]:
                raise ValueError("Incomplete or mismatched fit")
            if name == "original":
                initialization = finish["arms"]["true"]["initial"]
            elif finish["arms"]["true"]["initial"] != initialization:
                raise ValueError(
                    "Source populations received different initializations"
                )
            for arm in ("true", "swapped"):
                curve = d / f"curve-{arm}.json"
                history = read(curve)["mean_loss_per_1000"]
                if (
                    sha(curve) != finish["arms"][arm]["curve"]
                    or len(history) != 100
                    or not all(math.isfinite(v) for v in history)
                ):
                    raise ValueError("Incomplete training curve")
                for step in (5000, 30000, 100000):
                    key = f"{name}-{arm}-{step}"
                    p = d / f"head-{arm}-{step:06d}.pt"
                    sig = sha(p)
                    val = torch.load(p, map_location="cpu", weights_only=True)
                    if sig != finish["arms"][arm]["checkpoints"][str(step)] or (
                        val["parent"],
                        val["arm"],
                        val["step"],
                        val["stamp"],
                    ) != (parent, arm, step, stamp):
                        raise ValueError("Wrong trained head")
                    h = VisualUpdate()
                    h.load_state_dict(val["head"])
                    if not all(t.isfinite().all() for t in h.parameters()):
                        raise ValueError("Nonfinite fitted head")
                    file = f"{parent}-{key}.pt"
                    link(p, file)
                    cert["checkpoints"][parent][key] = dict(sha256=sig, file=file)
    atomic_json(out / "models.json", cert)
    atomic_json(HERE / "models-identity.json", dict(manifest=sha(out / "models.json")))
    print("24 checkpoint payloads verified")


if __name__ == "__main__":
    bind()
