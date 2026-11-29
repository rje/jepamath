"""Bind qualified physical histories, parent weights and genuine filmed futures."""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import tarfile

import numpy as np
from paired_future_train import atomic_json
from parent_crosscheck import sha
from sequence_learning.forecast import canonical, view
from signed_visual.train import draws

ROOT = Path("/mnt/data/jepamath/sequence-learning")
HERE = Path(__file__).resolve().parent


def prepare(stage):
    fit = stage == "fit"
    source = ROOT / stage
    first, quota = (117000000, 256) if fit else (118000000, 64)
    out = ROOT / ("payload" if fit else "heldout")
    out.mkdir(exist_ok=True)
    protocol = sha(ROOT / "frozen-protocol.md")
    if sha(HERE.parents[1] / "docs/2026-11-29-sequence-learning.md") != protocol:
        raise ValueError("Changed sequence protocol")
    old = ROOT.parent / "windowed-memory/renderer"
    for filename, expected in json.loads(
        (ROOT / "generator-hashes.json").read_text()
    ).items():
        if sha(old / filename) != expected:
            raise ValueError(f"Changed source file {filename}")
    rows = []
    exclusions = Counter()
    archive = out / f"{stage}.tar"
    with tarfile.open(archive.with_suffix(".part"), "w") as tar:
        for cell in range(4):
            records = json.loads(
                (source / f"scenes/cell-{cell}/manifest.json").read_text()
            )
            if len(records["rows"]) != quota:
                raise ValueError("Incomplete cell")
            exclusions.update(records["exclusions"])
            for r in records["rows"]:
                seed = r["seed"]
                start = 1 + cell // 2
                p = source / r["file"]
                if (
                    r["file"] != f"scenes/cell-{cell}/{seed}.npz"
                    or not first + cell * 10000
                    <= seed
                    < first + cell * 10000 + 10 * quota
                    or (r["cell"], r["starting_count"], r["hopper_side"])
                    != (cell, start, ("left", "right")[cell % 2])
                    or r["final_counts"] != [start, start + 1, start + 1, start + 2]
                    or sha(p) != r["sha256"]
                    or min(r["min_payload_pixels"], r["min_revealed_pixels"]) < 3
                ):
                    raise ValueError(f"Unexpected movie {seed}")
                with np.load(p) as z:
                    keys = {"queries", "box", "ring", "hopper"} | (
                        set() if fit else {"alternatives"}
                    )
                    if (
                        set(z.files) != keys
                        or z["box"].shape != (16, 16)
                        or not z["box"].any()
                    ):
                        raise ValueError("Wrong input archive")
                    q, _ = canonical(z["queries"], z["hopper"], z["ring"])
                    if not np.array_equal(q[:, :4], np.repeat(q[:1, :4], 4, axis=0)):
                        raise ValueError("Outcome visible before action")
                    for name, bit in (("first_only", 1), ("second_only", 2)):
                        frames = view(q[:, :51], name)
                        if not np.array_equal(frames, frames[np.arange(4) ^ bit]):
                            raise ValueError("Removed trip leaks into observation")
                    if not fit and z["alternatives"].shape != (16, 4, 128, 128, 3):
                        raise ValueError("Wrong candidate inventory")
                tar.add(p, arcname=r["file"])
                rows.append(r)
    if len({r["seed"] for r in rows}) != 4 * quota:
        raise ValueError("Repeated layout")
    archive.with_suffix(".part").replace(archive)
    m = dict(
        protocol=protocol,
        exclusions=dict(exclusions),
        generator=sha(ROOT / "generator-hashes.json"),
        render_driver=sha(HERE / "render.py"),
        replay=sha(ROOT / "renderer-replay.json"),
    )
    if fit:
        sources = ROOT.parent / "payload-history/payload"
        parent = json.loads((sources / "manifest.json").read_text())
        m.update({k: parent[k] for k in ("parents", "anchors", "rest")})
        m.update(
            fit=rows,
            fit_archive=sha(archive),
            draws=[hashlib.sha256(v.numpy().tobytes()).hexdigest() for v in draws()],
        )
        for arm in ("plain0", "plain1"):
            for group, role in (("anchors", "anchor"), ("rest", "rest")):
                path = sources / f"{arm}-{role}.pt"
                if sha(path) != m[group][arm]["sha256"]:
                    raise ValueError("Incorrect pretrained model")
                if not (out / path.name).exists():
                    os.link(path, out / path.name)
    else:
        m.update(rows=rows, archive=sha(archive))
    atomic_json(out / "manifest.json", m)
    atomic_json(
        HERE / f"{stage}-identity.json", dict(manifest=sha(out / "manifest.json"))
    )
    print(f"Qualified {len(rows)} {stage} layouts", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("fit", "test"))
    prepare(p.parse_args().stage)
