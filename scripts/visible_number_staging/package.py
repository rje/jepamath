"""Bind the four balanced 94M cells, physical-reader census and frozen 100k parents."""

from pathlib import Path
import json
import tarfile
from paired_future_train import atomic_json
from visible_number_staging.audit import audit, read, sha


def package(r):
    pilot = r.parent / "visible-number/clear-pilot"
    _, dev = audit(pilot, 93)
    if dev["correct"] != 320 or dev["displays"] != 320 or not dev["qualified"]:
        raise ValueError(
            "93M development reader did not recover 320 of 320 inventories"
        )
    if read(r / "development-check.json") != dev:
        raise ValueError("Different 93M development release")
    rows, confirmed = audit(r / "scenes", 94)
    atomic_json(r / "physical-check.json", confirmed)
    spec = read(r.parent / "postlanding-80m/weights/weights.json")
    parents = {arm: spec["parents"][arm] for arm in ("plain0", "plain1")}
    for arm, v in parents.items():
        src = r.parent / f"site-choice-s0/payload/{arm}"
        if {p.name: sha(p) for p in src.iterdir() if p.is_file()} != v:
            raise ValueError("Wrong 100k parent provenance")
    out = r / "reserved"
    temp = out / "visible.tmp"
    with tarfile.open(temp, "w") as tar:
        for row in rows:
            p = r / "scenes" / row["file"]
            tar.add(p, arcname=row["file"])
    archive = out / "scenes.tar"
    temp.replace(archive)
    reduced = [{k: row[k] for k in ("seed", "cell", "file", "sha256")} for row in rows]
    manifest = dict(
        family=94,
        rows=reduced,
        parents=parents,
        pilot_qualified=True,
        development_sha256=sha(r / "development-check.json"),
        scene_archive_sha256=sha(archive),
        physical_census_sha256=sha(r / "physical-check.json"),
        source_sha256=sha(r / "source-sha256.json"),
        protocol_sha256=sha(r / "code/docs/2026-11-29-visible-number-banks.md"),
    )
    atomic_json(out / "manifest.json", manifest)
    print(
        sha(out / "manifest.json"),
        confirmed["correct"],
        confirmed["displays"],
        flush=True,
    )


if __name__ == "__main__":
    package(Path("/mnt/data/jepamath/visible-number-94m"))
