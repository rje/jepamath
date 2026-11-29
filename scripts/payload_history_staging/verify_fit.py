"""Verify both fit histories and bind all staged checkpoints to the frozen parent."""

import argparse
import hashlib
import math
from pathlib import Path
import torch
from paired_future_train import atomic_json
from parent_crosscheck import sha
from payload_history import HistoryCorrection
from payload_history_cache import read
from spatial_motion import STEPS, MILESTONES

r = Path("/mnt/data/jepamath/payload-history")


def verify(i):
    p = f"plain{i}"
    out = r / f"s{i}/results"
    mp = r / "payload/manifest.json"
    m = read(mp)
    stamp = hashlib.sha256((sha(mp) + p).encode()).hexdigest()
    cert = read(out / "certificate.json")
    if read(out / "complete.json") != dict(
        stamp=stamp,
        steps=STEPS,
        parent=p,
        certificate_sha256=sha(out / "certificate.json"),
    ):
        raise ValueError("Completion mismatch")
    for key in ("files", "draws", "rest_family", "study"):
        if m[key] != cert[key]:
            raise ValueError(key)
    if (
        cert["parent"] != p
        or cert["stamp"] != stamp
        or cert["manifest_sha256"] != sha(mp)
        or cert["models"]
        != {k: m[k][p] for k in ("parents", "anchors", "located", "rest")}
    ):
        raise ValueError("Wrong fit ancestry")
    for k, n in (("81", 4096), ("73", 6144)):
        inventory = cert["inventory"][k]
        if inventory["layouts"] != 1024 or inventory["queries"] != n:
            raise ValueError("Incomplete fit layouts")
    summary = {}
    for method in ("true", "swapped"):
        ck = cert["methods"][method]
        curve = read(out / f"curve-{method}.json")
        if (
            sha(out / f"curve-{method}.json") != ck["curve_sha256"]
            or curve["stamp"] != stamp
            or [v["step"] for v in curve["curve"]] != list(range(1000, 100001, 1000))
            or not all(
                math.isfinite(v["mean_loss"]) and math.isfinite(v["last_loss"])
                for v in curve["curve"]
            )
        ):
            raise ValueError("Invalid fit losses")
        summary[method] = {}
        for k in MILESTONES:
            path = out / f"head-{method}-{k:06d}.pt"
            state = torch.load(path, map_location="cpu", weights_only=True)
            if (state["stamp"], state["parent"], state["arm"], state["step"]) != (
                stamp,
                p,
                method,
                k,
            ) or sha(path) != ck["heads"][str(k)]:
                raise ValueError("Wrong 81M head")
            h = HistoryCorrection(384)
            h.load_state_dict(state["head"], strict=True)
            if not all(torch.isfinite(v).all() for v in h.parameters()):
                raise ValueError("Nonfinite fit head")
            summary[method][str(k)] = dict(
                checkpoint_sha256=sha(path),
                training_loss=curve["curve"][k // 1000 - 1]["mean_loss"],
            )
    proof = dict(
        stamp=stamp,
        parent=p,
        rest_family=m["rest_family"],
        manifest_sha256=sha(mp),
        certificate_sha256=sha(out / "certificate.json"),
        inventory=cert["inventory"],
        methods=summary,
    )
    atomic_json(r / f"s{i}/verified.json", proof)
    print(p, proof, flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("seed", type=int, choices=(0, 1))
    verify(a.parse_args().seed)
