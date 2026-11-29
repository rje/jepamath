"""Score only the two qualified coherent 81M parents and replay from raw distances."""

import argparse
from pathlib import Path
import numpy as np
from parent_crosscheck import sha
from paired_future_train import atomic_json
from postlanding_rules import PARENTS, identity, verify_block
from postlanding_score import read
from two_trip_confirmation.run import networks
from two_trip_confirmation.scoring import raw_score
from signed_confirmation.rules import verify_rows, summarize, views, WINDOWS


def run(action, weights, data, refs, out):
    family = "history"
    spec = read(weights / "models.json")
    panel = data / "manifest.json"
    m = read(panel)
    pin = read(Path(__file__).with_name("frozen-96m.json"))
    ids = verify_rows(m["rows"])
    if (
        spec["registration"] != "8b1c51a"
        or spec["family"] != family
        or spec["step"] != 100000
        or spec["eligibility"].keys() != {"payload", "open", "opaque"}
        or pin["protocol"]
        != sha(
            Path(__file__).resolve().parents[2] / "docs/2026-11-29-signed-transfer.md"
        )
        or sha(panel) != pin["manifest"]
        or identity(ids) != pin["ids"]
    ):
        raise ValueError("Incorrect registered family, panel or order")
    parents = {}
    for i, arm in enumerate(PARENTS):
        proof = identity(
            dict(
                qualified_models=identity(spec),
                panel=sha(panel),
                family=family,
                parent=arm,
            )
        )
        if action == "score":
            args = networks(weights, spec, arm, refs)
        rows = []
        digests = []
        for begin in range(0, 256, 16):
            blockfile = out / f"{arm}-{begin:03}.json"
            if not blockfile.exists() and action == "score":
                part = []
                for r in m["rows"][begin : begin + 16]:
                    p = data / r["file"]
                    if sha(p) != r["sha256"]:
                        raise ValueError("Changed physical two-trip query or candidate")
                    with np.load(p) as z:
                        if set(z.files) != {
                            "queries",
                            "alternatives",
                            "box",
                            "hopper",
                            "ring",
                        }:
                            raise ValueError("Invalid raw panel")
                        part.append(
                            dict(
                                seed=r["seed"],
                                **raw_score(
                                    z,
                                    *args,
                                    make_views=views,
                                    windows=WINDOWS,
                                    bank_count=3,
                                ),
                            )
                        )
                atomic_json(
                    blockfile,
                    dict(proof=proof, parent=arm, stage="signed-transfer", rows=part),
                )
            b = read(blockfile)
            verify_block(b, proof, arm, "signed-transfer", ids[begin : begin + 16])
            rows += b["rows"]
            digests.append(sha(blockfile))
            if action == "score":
                print("scenes_done", i * 256 + len(rows), flush=True)
        score = summarize(rows, ids)
        summary = out / f"{arm}-summary.json"
        value = dict(parent=arm, family=family, proof=proof, summary=score)
        if action == "score":
            atomic_json(summary, value)
        elif read(summary) != value:
            raise ValueError(
                "CPU reanalysis disagrees with published per-parent report"
            )
        parents[arm] = dict(
            criteria=score["criteria"],
            passed=score["passed"],
            raw_block_sha256=digests,
            summary_sha256=sha(summary),
        )
    done = dict(
        family=family,
        models=identity(spec),
        panel=pin["manifest"],
        parents=parents,
        both_pass=all(p["passed"] for p in parents.values()),
    )
    if action == "score":
        atomic_json(out / "complete.json", done)
    elif read(out / "complete.json") != done:
        raise ValueError("Raw result disagrees with replication gate")
    print(f"Both parents pass: {done['both_pass']}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["audit", "score"])
    for key in ["weights", "data", "refs", "out"]:
        p.add_argument(key, type=Path)
    a = p.parse_args()
    run(a.action, a.weights, a.data, a.refs, a.out)
