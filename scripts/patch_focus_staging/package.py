"""Package only the fresh held-out movies and six archived uniform adapters. Reuse the original fit archive."""

import argparse
import hashlib
import json
import shutil
import tarfile
from pathlib import Path

import torch

from mixed_motion_train import TEST_COUNTS, validate
from paired_future_train import MILESTONES, atomic_json
from parent_crosscheck import sha
from patch_focus import validate_fit


def package(study):
    mixed = study.parent / "mixed-motion"
    original = mixed / "payload"
    prior = json.loads((original / "manifest.json").read_text())
    out = study / "payload"
    out.mkdir(exist_ok=True)
    m = {k: prior[k] for k in ("parents", "heads")}
    m["rows"] = [r for r in prior["rows"] if r["split"] == "fit"]
    m["mixed_manifest_sha256"] = sha(original / "manifest.json")
    m["weights_sha256"] = sha(out / "weights.npz")
    q = json.loads((study / "qualification.json").read_text())
    m["qualification_sha256"] = sha(study / "qualification.json")
    m["uniform"] = {}
    for i, arm in enumerate(("plain0", "plain1")):
        root = mixed / f"s{i}" / "results"
        complete = json.loads((root / "complete.json").read_text())
        expected = hashlib.sha256(
            (m["mixed_manifest_sha256"] + arm).encode()
        ).hexdigest()
        if complete != {"stamp": expected, "steps": 100000, "parent": arm}:
            raise ValueError("Incomplete prior uniform continuation")
        m["uniform"][arm] = {}
        for k in MILESTONES:
            source = root / f"head-intact-{k:06d}.pt"
            state = torch.load(source, map_location="cpu", weights_only=True)
            if state["stamp"] != expected or state["step"] != k:
                raise ValueError("Uniform source mismatch")
            dest = out / f"{arm}-uniform-{k:06d}.pt"
            shutil.copyfile(source, dest)
            m["uniform"][arm][str(k)] = sha(dest)
    with tarfile.open(out / "fresh.tmp", "w") as archive:
        for family, n in TEST_COUNTS.items():
            if q[f"{family}-confirm"]["layouts"] != n:
                raise ValueError("Unqualified panel")
            src = study / f"{family}-confirm"
            for c in range(4):
                prefix = "test" if family == "ordinary" else "cell"
                manifest = json.loads((src / f"{prefix}-{c}/manifest.json").read_text())
                for row in manifest["rows"]:
                    f = src / row["file"]
                    if sha(f) != row["sha256"]:
                        raise ValueError("Fresh movie checksum")
                    member = f"fresh/{family}/{row['file']}"
                    archive.add(f, arcname=member)
                    m["rows"].append(
                        dict(
                            seed=row["seed"],
                            split="confirm",
                            family=family,
                            cell=c,
                            light="both",
                            swaps=[],
                            file=member,
                            sha256=row["sha256"],
                        )
                    )
    validate(m)
    validate_fit(original, m, out)
    (out / "fresh.tmp").replace(out / "fresh.tar")
    atomic_json(out / "manifest.json", m)
    print(
        "Qualified 2,816 unchanged training layouts and 512 new held-out layouts, six frozen uniform checkpoints, fit-only weight checksum",
        m["weights_sha256"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", type=Path)
    package(p.parse_args().study.resolve())
