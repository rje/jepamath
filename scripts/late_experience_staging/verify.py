"""Verify all archived milestones, training histories, draw identity and exact frozen provenance."""

import argparse
import json
from pathlib import Path
import torch
from parent_crosscheck import sha
from screen_experience import identity, read
from context_future_train import ContextResidual
from mixed_motion_train import MotionForecast
from paired_future_train import atomic_json


def verify(study, i):
    arm = f"plain{i}"
    dest = study / f"s{i}" / "results"
    mp = study / "payload/manifest.json"
    m = read(mp)
    stamp = identity(mp, arm)
    cf = dest / "certificate.json"
    cert = read(cf)
    done = read(dest / "complete.json")
    if done != {
        "stamp": stamp,
        "steps": 100000,
        "parent": arm,
        "certificate_sha256": sha(cf),
    }:
        raise ValueError("Completion mismatch")
    if (
        cert["study"],
        cert["parent"],
        cert["step"],
        cert["stamp"],
        cert["manifest_sha256"],
    ) != (m["study"], arm, 100000, stamp, sha(mp)):
        raise ValueError("Training stamp")
    for k in (
        "fit_archive_sha256",
        "fit_weights_sha256",
        "fit_qualification_sha256",
        "protocol_sha256",
        "outcome_protocol",
        "draws",
    ):
        if cert[k] != m[k]:
            raise ValueError(f"Training source mismatch: {k}")
    if cert["parent_files"] != m["parents"][arm] or cert["frozen_models"] != {
        k: m[k][arm] for k in ("anchors", "located", "varied")
    }:
        raise ValueError("Frozen predictor identity")
    dim = read(study.parent / f"site-choice-s0/payload/{arm}/args.json")["dim"]
    model = MotionForecast(dim, ContextResidual(dim))
    curves = {}
    for name in ("intact", "permuted"):
        hashes = cert["methods"][name]
        for k in (5000, 30000, 100000):
            f = dest / f"head-{name}-{k:06}.pt"
            if hashes["heads"][str(k)] != sha(f):
                raise ValueError("Trained head checksum")
            a = torch.load(f, weights_only=True, map_location="cpu")
            if (a["parent"], a["treatment"], a["step"], a["stamp"]) != (
                arm,
                name,
                k,
                stamp,
            ):
                raise ValueError("Trained checkpoint identity")
            model.load_state_dict(a["head"], strict=True)
            if not all(torch.isfinite(v).all() for v in model.parameters()):
                raise ValueError("Nonfinite endpoint")
        p = dest / f"curve-{name}.json"
        if sha(p) != hashes["curve_sha256"]:
            raise ValueError("Training history checksum")
        a = read(p)
        curve = a["curve"]
        if (a["stamp"], a["parent"], a["treatment"]) != (stamp, arm, name) or [
            v["step"] for v in curve
        ] != list(range(1000, 100001, 1000)):
            raise ValueError("Incomplete training loss history")
        curves[name] = {
            str(k): curve[k // 1000 - 1]["mean_loss"]
            for k in (1000, 5000, 30000, 100000)
        }
    state = read(study.parent / f"cloud/state/late-experience-s{i}.json")
    if state["outcome"] != "done" or any(
        e.get("destroy_pending") or e.get("end") is None for e in state["episodes"]
    ):
        raise ValueError("Unclosed rental")
    report = dict(
        parent=arm,
        study=m["study"],
        step=100000,
        stamp=stamp,
        manifest_sha256=sha(mp),
        certificate_sha256=sha(cf),
        complete_sha256=sha(dest / "complete.json"),
        trained_commit=state["episodes"][-1]["commit"],
        heads=cert["methods"],
        mean_loss_per_1000=curves,
        spend=state["spent"],
    )
    atomic_json(dest.parent / "verified.json", report)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", type=Path)
    p.add_argument("seed", type=int, choices=(0, 1))
    a = p.parse_args()
    verify(a.study.resolve(), a.seed)
