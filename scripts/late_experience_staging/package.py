"""Create the fit-only 73M payload after source physics and the independent 80M protocol freeze."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import numpy as np
from late_experience_train import freeze_draws
from paired_future_train import atomic_json
from parent_crosscheck import sha
from patch_focus import group_weights

FREEZE = "a7c0a86"
GUARDS = {
    "docs/2026-11-29-postlanding-80m.md": "db4a5538e47c088bd7da1903f316ffaf1438a7b3ccb0b6e2e0358eb2c2a6eb92",
    "scripts/postlanding_rules.py": "128723734dc1cc9224a754e6b00bf3d0d339582bd221169ca3e403e5115199df",
}


def read(f):
    return json.loads(f.read_text())


def package(study):
    evidence = study.parent / "screen-experience"
    out = study / "payload"
    out.mkdir(exist_ok=True)
    commit = subprocess.check_output(["git", "rev-parse", FREEZE], text=True).strip()
    for name, digest in GUARDS.items():
        actual = subprocess.check_output(["git", "show", f"{commit}:{name}"])
        if hashlib.sha256(actual).hexdigest() != digest:
            raise ValueError("80M guard identity")
    rows = read(evidence / "fit-rows.json")
    q = read(evidence / "fit-qualification.json")
    if (
        len(rows) != 1024
        or len({r["seed"] for r in rows}) != 1024
        or any(r["seed"] // 1_000_000 != 73 for r in rows)
        or any(sum(r["cell"] == c for r in rows) != 256 for c in range(4))
        or q["layouts"] != 1024
        or q["max_physics_delta"] > 1e-6
    ):
        raise ValueError("Incomplete 73M qualification")
    if any(q["hidden_late_moving"]) or any(q["open_late_moving"]):
        raise ValueError("Expected physically settled 73M fit suffixes")
    weights = {}
    for row in rows:
        f = evidence / "fit" / row["file"]
        if sha(f) != row["sha256"]:
            raise ValueError("Actual fit source checksum")
        with np.load(f) as z:
            w, _ = group_weights(z["open_queries"], z["open_box"], row["seed"], 0)
            weights[str(row["seed"])] = w
    weight_file = out / "fit-weights.npz"
    np.savez_compressed(weight_file, **weights)
    src = evidence / "payload/fit.tar"
    dest = out / "fit.tar"
    if sha(src) != q["archive_sha256"]:
        raise ValueError("73M archive checksum")
    if not dest.exists():
        os.link(src, dest)
    if sha(dest) != q["archive_sha256"]:
        raise ValueError("Fit-only staging identity")
    routed = study.parent / "phase-routing/payload"
    orig = read(routed / "manifest.json")
    m = {k: orig[k] for k in ("parents", "anchors", "located", "varied")}
    for arm in ("plain0", "plain1"):
        for short, key in (
            ("anchor", "anchors"),
            ("located", "located"),
            ("varied", "varied"),
        ):
            name = f"{arm}-{short}.pt"
            if sha(routed / name) != m[key][arm]["sha256"]:
                raise ValueError("Starting head identity")
            shutil.copyfile(routed / name, out / name)
    _, _, sched = freeze_draws(1024, 100000)
    m.update(
        study="73M-fit-only-for-80M",
        fit=rows,
        fit_archive_sha256=q["archive_sha256"],
        fit_weights_sha256=sha(weight_file),
        fit_qualification_sha256=sha(evidence / "fit-qualification.json"),
        protocol_sha256=sha(study / "frozen-protocol.md"),
        outcome_protocol=dict(
            commit=commit, files=GUARDS, time_utc="2026-11-29 03:02:05"
        ),
        draws=sched,
    )
    expected = {
        "manifest.json",
        "fit-weights.npz",
        "fit.tar",
        *(
            f"plain{i}-{tag}.pt"
            for i in (0, 1)
            for tag in ("anchor", "located", "varied")
        ),
    }
    atomic_json(out / "manifest.json", m)
    if {p.name for p in out.iterdir()} != expected:
        raise ValueError("Unexpected files in isolated fit payload")
    print(
        "Qualified 1,024 73M fit layouts; sole movie archive fit.tar; independent 80M guard",
        commit,
        "training manifest",
        sha(out / "manifest.json"),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", type=Path)
    package(p.parse_args().study.resolve())
