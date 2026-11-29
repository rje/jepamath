"""Pack the frozen 79M inputs or independently bind prior 80M eligibility to these models."""

import argparse
from pathlib import Path
import shutil
import tarfile

from paired_future_train import atomic_json
from parent_crosscheck import sha
from payload_confirmation import PANEL, PROTOCOL, check_gate
from postlanding_rules import identity
from postlanding_score import read
from postlanding_staging.audit import audit


def pack(root):
    mp = root / "manifest.json"
    if sha(mp) != PANEL or sha(root / "frozen-protocol.md") != PROTOCOL:
        raise ValueError("Input identity mismatch")
    dest = root / "reserved"
    dest.mkdir(exist_ok=True)
    temp = dest / "scenes.tmp"
    with tarfile.open(temp, "w") as archive:
        for row in read(mp)["rows"]:
            p = root / row["file"]
            if sha(p) != row["sha256"]:
                raise ValueError("Stimulus hash mismatch")
            archive.add(p, arcname=row["file"])
    temp.replace(dest / "scenes.tar")
    shutil.copyfile(mp, dest / "manifest.json")


def bind(root):
    prior = root.parent / "postlanding-80m"
    for stage in ("open", "opaque"):
        if not (prior / f"{stage}-results/complete.json").exists() or not audit(
            prior, stage
        ):
            raise SystemExit(
                f"79M stays sealed pending replicated {stage} eligibility."
            )
    weights = read(prior / "weights/weights.json")
    release = dict(
        models=identity(weights),
        learned_gain_both=read(prior / "opaque-results/complete.json")[
            "attribution_both_pass"
        ],
        **{stage: read(prior / f"{stage}-audit.json") for stage in ("open", "opaque")},
    )
    check_gate(release, weights)
    folder = root / "release"
    folder.mkdir(exist_ok=True)
    atomic_json(folder / "release.json", release)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["pack", "bind"])
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    (pack if args.action == "pack" else bind)(args.root)
