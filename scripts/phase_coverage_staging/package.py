"""Qualify 69M open inputs and pin the two qualified, correctly located starting heads."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
import time
import numpy as np
from paired_future_train import atomic_json
from parent_crosscheck import sha
from phase_coverage import check_inputs, start_state


def read(p):
    return json.loads(p.read_text())


def package(study):
    study = study.resolve()
    mixed = study.parent / "mixed-motion/payload"
    patch = study.parent / "patch-focus"
    out = study / "payload"
    pm = patch / "payload/manifest.json"
    prior = read(mixed / "manifest.json")
    focused = read(pm)
    m = {k: prior[k] for k in ("parents", "heads")}
    m.update(
        mixed_manifest_sha256=sha(mixed / "manifest.json"),
        patch_manifest_sha256=sha(pm),
        weights_sha256=focused["weights_sha256"],
        located={},
        rows=[r for r in prior["rows"] if r["split"] == "fit"],
    )
    if focused["mixed_manifest_sha256"] != m["mixed_manifest_sha256"]:
        raise ValueError("Original fit identity")
    shutil.copyfile(patch / "payload/weights.npz", out / "weights.npz")
    for i, arm in enumerate(("plain0", "plain1")):
        src = patch / f"s{i}"
        p = read(src / "located-100000-provenance.json")
        files = {
            "manifest": pm,
            "head": src / "results/head-located-100000.pt",
            "analysis": src / "analysis-100000.json",
            "scores": src / "results/located-100000.json",
            "complete": src / "results/complete.json",
        }
        if (
            p
            != {
                "parent": arm,
                "step": 100000,
                "treatment": "located",
                "sha256": {k: sha(f) for k, f in files.items()},
            }
            or not read(files["analysis"])["ordinary_visible_pass"]
        ):
            raise ValueError("Patch head did not qualify")
        shutil.copyfile(files["head"], out / f"{arm}-located.pt")
        m["located"][arm] = {
            "sha256": p["sha256"]["head"],
            "stamp": read(files["complete"])["stamp"],
            "provenance_sha256": sha(src / "located-100000-provenance.json"),
        }
        start_state(out, m, arm)
    fresh = study / "ordinary-confirm"
    used = {r["seed"] for r in prior["rows"] + focused["rows"]}
    rejects = Counter()
    with tarfile.open(out / "fresh.tmp", "w") as archive:
        for c in range(4):
            mp = fresh / f"test-{c}/manifest.json"
            while not mp.exists():
                time.sleep(3)
            scene_manifest = read(mp)
            rows = scene_manifest["rows"]
            rejects.update(scene_manifest.get("rejects", {}))
            if len(rows) != 64:
                raise ValueError("Fresh cell count")
            for row in rows:
                seed = row["seed"]
                if (
                    seed in used
                    or not 69_000_000 + 10000 * c <= seed < 69_001_000 + 10000 * c
                    or row["start"] != 1 + c // 2
                    or row["hopper"] != ("left", "right")[c % 2]
                    or min(row["approach_gaps_m"]) <= 0.02
                ):
                    raise ValueError("Fresh layout identity")
                used.add(seed)
                scene = fresh / row["file"]
                if sha(scene) != row["sha256"]:
                    raise ValueError("Fresh image checksum")
                with np.load(scene) as z:
                    for light in ("lit", "unshadowed"):
                        q = z[light + "_queries"]
                        alts = z[light + "_alternatives"]
                        hp = z[light + "_hopper"]
                        if (
                            q.shape != (3, 32, 128, 128, 3)
                            or alts.shape != (12, 4, 128, 128, 3)
                            or not np.array_equal(q[0, :12], q[1, :12])
                            or not np.array_equal(q[0, :12], q[2, :12])
                        ):
                            raise ValueError("Fresh common history or candidate bank")
                        if (
                            np.max(
                                np.sum(
                                    (q[1, [15, 16]] != q[2, [15, 16]]).any(-1) & ~hp,
                                    axis=(1, 2),
                                )
                            )
                            < 6
                        ):
                            raise ValueError("No visible early separation")
                member = "fresh/" + row["file"]
                archive.add(scene, arcname=member)
                m["rows"].append(
                    dict(
                        seed=seed,
                        split="confirm",
                        family="ordinary",
                        cell=c,
                        light="both",
                        swaps=[],
                        file=member,
                        sha256=row["sha256"],
                    )
                )
    check_inputs(mixed, out, m)
    (out / "fresh.tmp").replace(out / "fresh.tar")
    atomic_json(out / "manifest.json", m)
    atomic_json(
        study / "qualification.json",
        dict(
            layouts=256,
            cell_counts=[64] * 4,
            lights=["lit", "unshadowed"],
            rejected=dict(rejects),
            fit_layouts=2816,
            manifest_sha256=sha(out / "manifest.json"),
            archive_sha256=sha(out / "fresh.tar"),
        ),
    )
    print(
        "Qualified all 256 new ordinary layouts and both frozen patch heads", flush=True
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", type=Path)
    package(p.parse_args().study)
