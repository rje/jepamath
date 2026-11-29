"""Recheck both completed fit arms and assemble the exact frozen inference weights."""

import hashlib
import os
from pathlib import Path
import torch
import math
from parent_crosscheck import sha
from payload_history_cache import read
from paired_future_train import atomic_json
from sequence_learning.forecast import SequenceUpdate

root = Path("/mnt/data/jepamath/sequence-learning")


def bind():
    data = root / "payload"
    m = read(data / "manifest.json")
    digest = sha(data / "manifest.json")
    if read(Path(__file__).with_name("fit-identity.json"))["manifest"] != digest:
        raise ValueError("Changed training manifest")
    out = root / "weights"
    out.mkdir(exist_ok=True)
    spec = dict(
        fit_manifest=digest, fit={}, **{k: m[k] for k in ("parents", "anchors", "rest")}
    )

    def link(p, name):
        dest = out / name
        if dest.exists():
            if sha(dest) != sha(p):
                raise ValueError("Existing bound model changed")
        else:
            os.link(p, dest)

    for i in range(2):
        parent = f"plain{i}"
        results = root / f"s{i}/results"
        c = read(results / "complete.json")
        stamp = hashlib.sha256((digest + parent).encode()).hexdigest()
        if (c["parent"], c["manifest"], c["stamp"]) != (parent, digest, stamp) or c[
            "arms"
        ]["true"]["initial"] != c["arms"]["swapped"]["initial"]:
            raise ValueError("Different arms, baseline or parent")
        spec["fit"][parent] = dict(stamp=stamp)
        for role, key in (("rest", "rest"), ("anchor", "anchors")):
            p = data / f"{parent}-{role}.pt"
            if sha(p) != m[key][parent]["sha256"]:
                raise ValueError("Different base")
            link(p, p.name)
        for arm, cert in c["arms"].items():
            curve = results / f"curve-{arm}.json"
            values = read(curve)["mean_loss_per_1000"]
            if (
                sha(curve) != cert["curve"]
                or len(values) != 100
                or not all(math.isfinite(v) for v in values)
            ):
                raise ValueError("Incomplete loss curve")
            for k in (5000, 30000, 100000):
                p = results / f"head-{arm}-{k:06d}.pt"
                d = torch.load(p, map_location="cpu", weights_only=True)
                if sha(p) != cert["checkpoints"][str(k)] or (
                    d["arm"],
                    d["step"],
                    d["stamp"],
                    d["parent"],
                ) != (arm, k, stamp, parent):
                    raise ValueError("Wrong model milestone")
                h = SequenceUpdate()
                h.load_state_dict(d["head"], strict=True)
                if not all(torch.isfinite(t).all() for t in h.parameters()):
                    raise ValueError("Nonfinite fitted weights")
            link(p, f"{parent}-{arm}.pt")
            spec["fit"][parent][arm] = sha(p)
    archive = root / "baseline-source.tar.gz"
    if (
        sha(archive)
        != read(Path(__file__).with_name("baseline-identity.json"))["source"]
    ):
        raise ValueError("Wrong historical comparison source")
    link(archive, archive.name)
    atomic_json(out / "models.json", spec)
    atomic_json(
        Path(__file__).with_name("models-identity.json"),
        dict(manifest=sha(out / "models.json")),
    )
    print("Both parents' 12 milestones and four complete loss curves verified.")


if __name__ == "__main__":
    bind()
