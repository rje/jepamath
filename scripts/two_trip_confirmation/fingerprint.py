"""Bind the physical lead's 90M inventory and complete archive without evaluating a model."""

import argparse
from pathlib import Path
from parent_crosscheck import sha
from paired_future_train import atomic_json
from postlanding_rules import identity
from postlanding_score import read
from two_trip_confirmation.rules import verify_rows


def check(root, accepted_manifest, accepted_archive):
    q = read(root / "qualification.json")
    source = root / "reserved"
    mp = source / "manifest.json"
    archive = source / "scenes.tar"
    protocol = "e6402c20e4d322aa51cf9c4a3bb0d9a7f55917bf4ad2bd29ae23ba009f1fe596"
    if (
        q["manifest_sha256"] != accepted_manifest
        or sha(mp) != accepted_manifest
        or q["archive_sha256"] != accepted_archive
        or sha(archive) != accepted_archive
    ):
        raise ValueError("Actual qualified data do not match the supplied fingerprints")
    m = read(mp)
    if (
        any(
            x != protocol
            for x in (
                q["protocol_sha256"],
                m["protocol_sha256"],
                sha(root / "frozen-protocol.md"),
            )
        )
        or m["study"] != "90M-two-transfer-memory"
        or q["model_results"] is not None
    ):
        raise ValueError("Missing blind registered panel")
    ids = verify_rows(m["rows"])
    pin = dict(
        manifest=accepted_manifest,
        archive=accepted_archive,
        ids=identity(ids),
        protocol=protocol,
        physical_qualification=sha(root / "qualification.json"),
    )
    output = Path(__file__).with_name("frozen-90m.json")
    if output.exists() and read(output) != pin:
        raise ValueError("Previous frozen panel differs")
    atomic_json(output, pin)
    print(pin)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("manifest")
    p.add_argument("archive")
    a = p.parse_args()
    check(a.source, a.manifest, a.archive)
