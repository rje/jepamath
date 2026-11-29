"""Independently reconstruct open qualification or the final opaque result from raw blocks."""

import argparse
import json
from pathlib import Path
from paired_future_train import atomic_json
from parent_crosscheck import sha
from postlanding_rules import PARENTS, analyze, identity, verify_block, verify_rows
from postlanding_score import proof_for, read, verify_open_release


def audit(root, stage):
    weights = read(root / "weights/weights.json")
    manifest = root / stage / "manifest.json"
    meta = read(manifest)
    if sha(manifest) != weights["panel_manifests"][stage] or meta["stage"] != stage:
        raise ValueError("Different registered stage")
    ids = verify_rows(meta["rows"])
    result = root / f"{stage}-results"
    parents = {}
    summaries = {}
    if stage == "opaque":
        verify_open_release(root / "release", weights, meta)
    for arm in PARENTS:
        rows = []
        hashes = []
        proof = proof_for(weights, meta, stage, arm)
        for begin in range(0, 256, 16):
            file = result / f"{arm}-{begin:03}.json"
            block = read(file)
            verify_block(block, proof, arm, stage, ids[begin : begin + 16])
            rows += block["rows"]
            hashes.append(sha(file))
        x = analyze(rows, stage, ids)
        summaries[arm] = x
        report = result / f"{arm}-summary.json"
        if read(report) != dict(proof=proof, parent=arm, stage=stage, summary=x):
            raise ValueError("Published metrics differ from raw scores")
        parents[arm] = dict(
            proof=proof,
            gates=x["gates"]["intact"],
            raw_block_hashes=hashes,
            summary_sha256=sha(report),
        )
    both = all(v["intact_absolute"] for v in summaries.values())
    completed = dict(
        models=identity(weights),
        manifest=sha(manifest),
        stage=stage,
        layouts=256,
        intact_both_pass=both,
    )
    if stage == "opaque":
        completed["attribution_both_pass"] = all(
            x["attribution_pass"] for x in summaries.values()
        )
    if read(result / "complete.json") != completed:
        raise ValueError("Completion mismatch")
    checked = dict(
        stage=stage,
        intact_both_pass=both,
        models=identity(weights),
        paired_manifest=meta["paired_manifest"],
        layout_ids=identity(ids),
        parents=parents,
        open_manifest=weights["panel_manifests"]["open"],
    )
    atomic_json(root / f"{stage}-audit.json", checked)
    if stage == "open" and both:
        folder = root / "release"
        folder.mkdir(exist_ok=True)
        atomic_json(folder / "release.json", checked)
    print(json.dumps(completed), flush=True)
    return both


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("stage", choices=("open", "opaque"))
    a = p.parse_args()
    audit(a.root, a.stage)
