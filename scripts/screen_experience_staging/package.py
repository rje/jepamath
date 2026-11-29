"""Physically qualify 73/75M scenes, validate 74M, and build separately gated payloads."""

import argparse
import collections
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
import time
import numpy as np
from physical import physics
from jepagen.sampler import Template, load_yaml
from paired_future_train import atomic_json
from phase_routing import moving
from patch_focus import group_weights
from parent_crosscheck import sha


def read(p):
    return json.loads(p.read_text())


def inventory(study):
    prior = {}
    ids = set()
    for rel in (
        "hidden-one/reserved",
        "mixed-motion/payload",
        "ordinary-scale/payload/plain0",
        "patch-focus/payload",
        "phase-coverage/payload",
        "screen-phase/reserved",
        "phase-routing/payload",
        "screen-routing/reserved",
    ):
        f = study.parent / rel / "manifest.json"
        rows = read(f)["rows"]
        ids.update(r["seed"] for r in rows)
        prior[rel] = sha(f)
    return prior, ids


def check_screen(z, row, t):
    for k in ("alternatives", "box", "hopper", "ring", "union"):
        if not np.array_equal(z["open_" + k], z["hidden_" + k]):
            raise ValueError("Screen changed candidate geometry")
    op, hid = z["open_queries"], z["hidden_queries"]
    box = z["open_box"]
    hp = z["open_hopper"]
    if (
        not np.array_equal(op[:, :4], hid[:, :4])
        or op.shape != hid.shape
        or op.shape != (3, 32, 128, 128, 3)
        or box.shape != (16, 16)
    ):
        raise ValueError("Screened movie or starting reference changed")
    audit = row["audit"]
    if (
        audit["stock_leaks"]
        or audit["placed_leaks"]
        or audit["suffix_diff"] != [0, 0, 0]
        or len(audit["airborne_visible"]) != 2
        or min(audit["airborne_visible"]) < 3
    ):
        raise ValueError("Opaque scene leaks or hides incoming object")
    suffix = hid[:, 24:27, :, :, :][:, :, ~hp, :]
    if not np.array_equal(suffix[0], suffix[1]) or not np.array_equal(
        suffix[0], suffix[2]
    ):
        raise ValueError("Opaque last-three-frame identity")
    if ((hid[1, 16] != hid[2, 16]).any(-1) & ~hp).sum() < 6:
        raise ValueError("No incoming path separation")
    return dict(
        physics_max_delta=float(physics(row, t)),
        min_airborne_pixels=min(audit["airborne_visible"]),
        open_late_moving=moving(op[:, 7:27], hp).tolist(),
        hidden_late_moving=moving(hid[:, 7:27], hp).tolist(),
        raw_last_four_identical=bool(np.array_equal(op[:, -4:], hid[:, -4:])),
    )


def check_open(z, row):
    if min(row["approach_gaps_m"]) <= 0.02:
        raise ValueError("Ordinary physical separation")
    for l in ("lit", "unshadowed"):
        q = z[l + "_queries"]
        hp = z[l + "_hopper"]
        if (
            q.shape != (3, 32, 128, 128, 3)
            or z[l + "_alternatives"].shape != (12, 4, 128, 128, 3)
            or not np.array_equal(q[0, :12], q[1, :12])
            or not np.array_equal(q[0, :12], q[2, :12])
        ):
            raise ValueError("Ordinary common history")
        if (
            np.max(
                np.sum((q[1, [15, 16]] != q[2, [15, 16]]).any(-1) & ~hp, axis=(1, 2))
            )
            < 6
        ):
            raise ValueError("Ordinary route separation")
    return {}


def pack(study, family):
    prior, known = inventory(study)
    base, n, prefix = {
        "fit": (73_000_000, 256, "cell"),
        "ordinary": (74_000_000, 64, "test"),
        "confirm": (75_000_000, 64, "cell"),
    }[family]
    path = study / family
    out = study / ("held" if family == "confirm" else "payload")
    out.mkdir(exist_ok=True)
    rows = []
    audit = []
    rejects = collections.Counter()
    with tarfile.open(out / f"{family}.tmp", "w") as tar:
        for c in range(4):
            manifest = path / f"{prefix}-{c}/manifest.json"
            while not manifest.is_file():
                time.sleep(3)
            cell = read(manifest)
            part = cell["rows"]
            rejects.update(cell.get("rejects", {}))
            if len(part) != n:
                raise ValueError("Cell balance")
            t = load_yaml("configs/v4b_small.yaml", Template)
            t = t.model_copy(
                update={
                    "scene": t.scene.model_copy(
                        update={"hopper_sides": (("left", "right")[c % 2],)}
                    )
                }
            )
            for row in part:
                seed = row["seed"]
                p = path / row["file"]
                if (
                    seed in known
                    or not base + c * 10000 <= seed < base + c * 10000 + 10 * n
                    or row["start"] != 1 + c // 2
                    or row["hopper"] != ("left", "right")[c % 2]
                    or sha(p) != row["sha256"]
                ):
                    raise ValueError("Incorrect or reused layout")
                known.add(seed)
                with np.load(p) as z:
                    evidence = (
                        check_open(z, row)
                        if family == "ordinary"
                        else check_screen(z, row, t)
                    )
                rows.append(
                    dict(
                        seed=seed,
                        start=row["start"],
                        hopper=row["hopper"],
                        cell=c,
                        file=row["file"],
                        sha256=row["sha256"],
                    )
                )
                audit.append(dict(seed=seed, **evidence))
                tar.add(p, arcname=f"{family}/{row['file']}")
            print("verified", family, c, len(rows), flush=True)
    (out / f"{family}.tmp").replace(out / f"{family}.tar")
    report = dict(
        family=family,
        layouts=len(rows),
        cell_counts=[n] * 4,
        rejected=dict(rejects),
        prior_manifests=prior,
        archive_sha256=sha(out / f"{family}.tar"),
    )
    if family != "ordinary":
        for mode in ("open_late_moving", "hidden_late_moving"):
            report[mode] = np.mean([r[mode] for r in audit], axis=0).tolist()
        report["max_physics_delta"] = max(r["physics_max_delta"] for r in audit)
        report["min_airborne_pixels"] = min(r["min_airborne_pixels"] for r in audit)
        report["identical_raw_last_four_frames"] = sum(
            r["raw_last_four_identical"] for r in audit
        )
    atomic_json(study / f"{family}-rows.json", rows)
    atomic_json(study / f"{family}-qualification.json", report)
    if family == "confirm":
        atomic_json(out / "manifest.json", dict(rows=rows, qualification=report))


def finalize(study):
    out = study / "payload"
    src = study.parent / "phase-routing/payload"
    route = read(src / "manifest.json")
    m = {k: route[k] for k in ("parents", "anchors", "located", "varied")}
    for arm in ("plain0", "plain1"):
        for tag, section in (
            ("anchor", "anchors"),
            ("located", "located"),
            ("varied", "varied"),
        ):
            name = f"{arm}-{tag}.pt"
            if sha(src / name) != m[section][arm]["sha256"]:
                raise ValueError("Invalid frozen source adapter")
            shutil.copyfile(src / name, out / name)
    m.update(
        fit=read(study / "fit-rows.json"),
        ordinary=read(study / "ordinary-rows.json"),
        protocol=sha(study / "frozen-protocol.md"),
        phase_routing_manifest=sha(src / "manifest.json"),
    )
    for family in ("fit", "ordinary"):
        m[family + "_qualification"] = read(study / f"{family}-qualification.json")
    if {r["seed"] for r in m["fit"]} & {r["seed"] for r in m["ordinary"]}:
        raise ValueError("Split collision")
    if (study / "confirm-rows.json").exists():
        reserved = {r["seed"] for r in read(study / "confirm-rows.json")}
        if reserved.intersection(r["seed"] for r in m["fit"] + m["ordinary"]):
            raise ValueError("Hidden panel collision")
    weights = {}
    for row in m["fit"]:
        raw = study / "fit" / row["file"]
        if sha(raw) != row["sha256"]:
            raise ValueError("Changed source for revealed-outcome saliency")
        with np.load(raw) as z:
            w, _ = group_weights(z["open_queries"], z["open_box"], row["seed"], 0)
            weights[str(row["seed"])] = w
    saliency = out / "fit-weights.npz"
    np.savez_compressed(saliency, **weights)
    m["fit_weights_sha256"] = sha(saliency)
    atomic_json(out / "manifest.json", m)
    print(
        "Training and ordinary eligibility materials ready",
        sha(out / "manifest.json"),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", type=Path)
    p.add_argument("task", choices=("fit", "ordinary", "confirm", "finalize"))
    a = p.parse_args()
    if a.task == "finalize":
        finalize(a.study.resolve())
    else:
        pack(a.study.resolve(), a.task)
