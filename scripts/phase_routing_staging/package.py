"""Verify the 71M physical inventory and both experts' source certificates."""

import argparse
import hashlib
import json
import shutil
import tarfile
from pathlib import Path

import numpy as np
import torch
from paired_future_train import atomic_json
from parent_crosscheck import sha

PATCH = "f961828b9a44028838c7fae2bfbdaf3cea769c43ae869e5db62510ecbb4c8f88"
PHASE = "3ccd34068d65d7590fa9694ca269703b63eb1b3734bf96c58bae47d5566709db"


def read(p):
    return json.loads(p.read_text())


def package(root):
    out = root / "payload"
    out.mkdir(exist_ok=True)
    mixed = root.parent / "mixed-motion/payload"
    patch = root.parent / "patch-focus"
    phase = root.parent / "phase-coverage"
    pm = read(phase / "payload/manifest.json")
    if (
        sha(phase / "payload/manifest.json") != PHASE
        or sha(patch / "payload/manifest.json") != PATCH
        or pm["mixed_manifest_sha256"] != sha(mixed / "manifest.json")
    ):
        raise ValueError("Incorrect phase/patch/anchor provenance")
    m = dict(
        parents=pm["parents"],
        anchors=pm["heads"],
        located={},
        varied={},
        rows=[],
        protocol_sha256=sha(root / "frozen-protocol.md"),
    )
    known = {
        r["seed"]
        for study in (patch, phase)
        for r in read(study / "payload/manifest.json")["rows"]
    }
    for i, arm in enumerate(("plain0", "plain1")):
        anchor = mixed / f"{arm}-head.pt"
        if sha(anchor) != m["anchors"][arm]["sha256"]:
            raise ValueError("Wrong inherited anchor")
        shutil.copyfile(anchor, out / f"{arm}-anchor.pt")
        for treatment, study, frozen in (
            ("located", patch, PATCH),
            ("varied", phase, PHASE),
        ):
            p = study / f"s{i}"
            head = p / f"results/head-{treatment}-100000.pt"
            cert = p / f"{treatment}-100000-provenance.json"
            files = dict(
                head=head,
                scores=p / f"results/{treatment}-100000.json",
                analysis=p / "analysis-100000.json",
                complete=p / "results/complete.json",
                manifest=study / "payload/manifest.json",
            )
            result = {k: sha(f) for k, f in files.items()}
            stamp = hashlib.sha256((frozen + arm).encode()).hexdigest()
            state = torch.load(head, map_location="cpu", weights_only=True)
            if (
                read(cert)
                != dict(parent=arm, step=100000, treatment=treatment, sha256=result)
                or read(files["complete"])
                != dict(parent=arm, steps=100000, stamp=stamp)
                or state["stamp"] != stamp
                or state["step"] != 100000
                or any(not x.isfinite().all() for x in state["head"].values())
                or (
                    treatment == "located"
                    and not read(files["analysis"])["ordinary_visible_pass"]
                )
            ):
                raise ValueError("Incorrect 100k source checkpoint/certificate")
            shutil.copyfile(head, out / f"{arm}-{treatment}.pt")
            m[treatment][arm] = dict(
                sha256=result["head"],
                stamp=stamp,
                certificate_sha256=sha(cert),
                training_manifest=frozen,
            )
    rejected = {}
    case_hashes = {}
    with tarfile.open(out / "scenes.tmp", "w") as tar:
        for c in range(4):
            folder = root / "ordinary-confirm"
            part = folder / f"test-{c}/manifest.json"
            inventory = read(part)
            case_hashes[c] = sha(part)
            if len(inventory["rows"]) != 64:
                raise ValueError("Bad cell")
            rejected[c] = inventory["rejects"]
            for row in inventory["rows"]:
                seed = row["seed"]
                p = folder / row["file"]
                if (
                    not 71000000 + 10000 * c <= seed < 71000256 + 10000 * c
                    or seed in known
                    or row["start"] != 1 + c // 2
                    or row["hopper"] != ("left", "right")[c % 2]
                    or row["shadows"] != "both"
                    or min(row["approach_gaps_m"]) <= 0.02
                    or sha(p) != row["sha256"]
                ):
                    raise ValueError("Bad scene or physical endpoint")
                known.add(seed)
                with np.load(p) as z:
                    for l in ("lit", "unshadowed"):
                        q = z[l + "_queries"]
                        bank = z[l + "_alternatives"]
                        hopper = z[l + "_hopper"]
                        if (
                            q.shape != (3, 32, 128, 128, 3)
                            or bank.shape != (12, 4, 128, 128, 3)
                            or not np.array_equal(q[0, :12], q[1, :12])
                            or not np.array_equal(q[0, :12], q[2, :12])
                            or max(
                                (
                                    (q[1, [15, 16]] != q[2, [15, 16]]).any(-1) & ~hopper
                                ).sum(axis=(1, 2))
                            )
                            < 6
                        ):
                            raise ValueError(
                                "Common history, candidate shape or route separation"
                            )
                tar.add(p, arcname="scenes/" + row["file"])
                m["rows"].append(dict(row, cell=c))
    (out / "scenes.tmp").replace(out / "scenes.tar")
    atomic_json(out / "manifest.json", m)
    atomic_json(
        root / "qualification.json",
        dict(
            layouts=256,
            cells=[64] * 4,
            rejected=rejected,
            cell_hashes=case_hashes,
            manifest_sha256=sha(out / "manifest.json"),
            archive_sha256=sha(out / "scenes.tar"),
            protocol_sha256=m["protocol_sha256"],
        ),
    )
    print(
        "Both pairs of stamped 100k experts and 256 fresh physical layouts qualified."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    package(p.parse_args().root)
