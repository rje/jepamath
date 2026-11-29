"""Freeze alternative starting heads locally, then bind the selected one to a qualified gate."""

import argparse
import hashlib
import json
from pathlib import Path
import os
import shutil
import subprocess
import torch

from paired_future_train import atomic_json
from parent_crosscheck import sha
from payload_history_cache import read
from payload_history_train import draws

ROOT = Path("/mnt/data/jepamath/payload-history")
OLD = ROOT.parent / "late-experience"
FIT = ROOT.parent / "payload-fit-81m"
DIRECT = ROOT.parent / "postlanding-80m"
TRANSFER = ROOT.parent / "empty-claw-confirm"
OUTCOME = {
    "2026-11-29-history-confirm.md": "a5d2fe0fd18072528c916ac07e1d151740935418035c126802fd53b24e159441",
    "2026-11-29-history-start.md": "42b9404fe7d1069f07674dde23d4d33bd6757c76422bb640a486f33adef4b396",
}


def link(src, dst):
    if dst.exists():
        if os.path.samefile(src, dst) or sha(src) == sha(dst):
            return
        raise ValueError(f"Conflicting staged file {dst}")
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


def candidate_sources():
    old = read(OLD / "payload/manifest.json")
    sources = {k: old[k] for k in ("parents", "anchors", "located", "varied")}
    sources["intact"] = {}
    for i in (0, 1):
        p = f"plain{i}"
        for key in ("anchors", "located", "varied"):
            role = "anchor" if key == "anchors" else key
            path = OLD / "payload" / f"{p}-{role}.pt"
            state = torch.load(path, map_location="cpu", weights_only=True)
            spec = old[key][p]
            if sha(path) != spec["sha256"] or (state["stamp"], state["step"]) != (
                spec["stamp"],
                100000,
            ):
                raise ValueError("Starting head changed")
        src = OLD / f"s{i}/results"
        c = read(src / "certificate.json")
        f = src / "head-intact-100000.pt"
        done = read(src / "complete.json")
        state = torch.load(f, map_location="cpu", weights_only=True)
        if (
            c["parent"] != p
            or c["manifest_sha256"] != sha(OLD / "payload/manifest.json")
            or done
            != {
                "parent": p,
                "steps": 100000,
                "stamp": c["stamp"],
                "certificate_sha256": sha(src / "certificate.json"),
            }
            or c["methods"]["intact"]["heads"]["100000"] != sha(f)
            or (state["parent"], state["step"], state["treatment"], state["stamp"])
            != (p, 100000, "intact", c["stamp"])
        ):
            raise ValueError("Invalid 73M completed parent")
        sources["intact"][p] = dict(
            sha256=sha(f),
            stamp=c["stamp"],
            certificate_sha256=sha(src / "certificate.json"),
            training_manifest=c["manifest_sha256"],
        )
    return sources


def freeze():
    spec = candidate_sources()
    held = {n: sha(ROOT / "code/docs" / n) for n in OUTCOME}
    if held != OUTCOME or sha(ROOT / "frozen-protocol.md") != sha(
        ROOT / "code/docs/2026-11-29-payload-history.md"
    ):
        raise ValueError("Protocol identity changed")
    spec.update(
        held_protocols=held,
        fit_protocol_sha256=sha(ROOT / "frozen-protocol.md"),
        inputs={
            s: {k: sha(p) for k, p in group.items()}
            for s, group in {
                "81": {
                    "archive": FIT / "fit.tar",
                    "manifest": FIT / "manifest.json",
                    "qualification": FIT / "qualification.json",
                },
                "73": {
                    "archive": OLD / "payload/fit.tar",
                    "manifest": OLD / "payload/manifest.json",
                },
            }.items()
        },
        draws=draws()[1],
    )
    dest = ROOT / "frozen-sources.json"
    if dest.exists() and read(dest) != spec:
        raise ValueError("Immutable source freeze changed")
    atomic_json(dest, spec)
    return spec


def decide():
    weights = read(DIRECT / "weights/weights.json")
    digest = hashlib.sha256(
        json.dumps(weights, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    frozen = read(ROOT / "frozen-sources.json")
    for parent in ("plain0", "plain1"):
        if any(
            weights["intact"][parent][k] != frozen["intact"][parent][k]
            for k in ("sha256", "stamp")
        ):
            raise ValueError("Direct assessment used other starting candidates")

    def gate(stage):
        result = DIRECT / f"{stage}-results/complete.json"
        audit = DIRECT / f"{stage}-audit.json"
        if not result.exists() or not audit.exists():
            raise SystemExit(f"Waiting for independent 80M {stage} gate")
        a, d = read(audit), read(result)
        if (
            a["stage"] != stage
            or a["intact_both_pass"] != d["intact_both_pass"]
            or a["models"] != d["models"]
            or a["models"] != digest
        ):
            raise ValueError("80M audit disagrees with completion")
        return a["intact_both_pass"], {"complete": sha(result), "audit": sha(audit)}

    opened, op = gate("open")
    records = {"80M-open": op}
    if not opened:
        return "varied", records
    opaque, oc = gate("opaque")
    records["80M-opaque"] = oc
    if not opaque:
        return "intact", records
    p = TRANSFER / "results/complete.json"
    if not p.exists():
        raise SystemExit("Waiting for conditional 79M transfer")
    result = read(p)
    per = {
        f"plain{i}": read(p.parent / f"plain{i}-summary.json")["summary"]["passed"]
        for i in (0, 1)
    }
    if (
        result["passed"] != per
        or result["both_pass"] != all(per.values())
        or result["panel"] != sha(TRANSFER / "manifest.json")
    ):
        raise ValueError("79M decision identity mismatch")
    if result["both_pass"]:
        raise SystemExit("Skip 81M. Both 80M gates and conditional direct 79M passed.")
    records["79M-direct"] = {"complete": sha(p), "parents": per}
    return "intact", records


def package():
    spec = freeze()
    base, decision = decide()
    dest = ROOT / "payload"
    dest.mkdir(exist_ok=True)
    files = {
        "fit-81.tar": FIT / "fit.tar",
        "fit-73.tar": OLD / "payload/fit.tar",
        "manifest-81.json": FIT / "manifest.json",
        "manifest-73.json": OLD / "payload/manifest.json",
        "qualification-81.json": FIT / "qualification.json",
        "frozen-sources.json": ROOT / "frozen-sources.json",
        "protocol.md": ROOT / "frozen-protocol.md",
    }
    for n in OUTCOME:
        files[n] = ROOT / "code/docs" / n
    for i in (0, 1):
        p = f"plain{i}"
        for role in ("anchor", "located"):
            files[f"{p}-{role}.pt"] = OLD / "payload" / f"{p}-{role}.pt"
        files[f"{p}-rest.pt"] = (
            OLD / f"s{i}/results/head-intact-100000.pt"
            if base == "intact"
            else OLD / "payload" / f"{p}-varied.pt"
        )
    for n, source in files.items():
        link(source, dest / n)
    sources = {k: spec[k] for k in ("parents", "anchors", "located")}
    m = dict(
        study="81M-history-and-73M-rehearsal",
        rest_family=base,
        decision=decision,
        rest=spec[base],
        draws=spec["draws"],
        files={n: sha(p) for n, p in files.items()},
        code_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT / "code", text=True
        ).strip(),
        **sources,
    )
    atomic_json(dest / "manifest.json", m)
    print(base, sha(dest / "manifest.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=("freeze", "package"))
    a = p.parse_args()
    freeze() if a.step == "freeze" else package()
