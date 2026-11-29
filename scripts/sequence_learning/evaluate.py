"""Audit two-event forecasting from uninterrupted blocks of video."""

import argparse
import hashlib
from pathlib import Path
import numpy as np
import torch
from parent_crosscheck import sha
from paired_future_train import atomic_json
from payload_history_cache import read
from signed_visual.forecast import network_files
from sequence_learning.forecast import SequenceUpdate
from sequence_learning.rules import verify_rows
from sequence_learning.score import report, score_layout


def load_heads(weights, m, parent, net):
    spec = m["fit"][parent]
    heads = {}
    for arm in ("true", "swapped"):
        path = weights / f"{parent}-{arm}.pt"
        if sha(path) != spec[arm]:
            raise ValueError("Wrong fitted arm")
        d = torch.load(path, map_location="cpu", weights_only=True)
        if (d["parent"], d["arm"], d["step"], d["stamp"]) != (
            parent,
            arm,
            100000,
            spec["stamp"],
        ):
            raise ValueError("Different 100k example")
        head = SequenceUpdate()
        head.load_state_dict(d["head"], strict=True)
        heads[arm] = head.to(net).eval()
    return heads


def run(action, data, weights, refs, out):
    here = Path(__file__).resolve().parent
    m = read(data / "manifest.json")
    pin = read(here / "test-identity.json")["manifest"]
    bind = read(weights / "models.json")
    fit = m["protocol"]
    if (
        sha(weights / "models.json") != read(here / "models-identity.json")["manifest"]
        or sha(data / "manifest.json") != pin
        or bind["fit_manifest"] != read(here / "fit-identity.json")["manifest"]
        or fit != sha(here.parents[1] / "docs/2026-11-29-sequence-learning.md")
    ):
        raise ValueError("Unexpected test or training protocol")
    ids = verify_rows(m["rows"], 118000000)
    summaries = {}
    for i, parent in enumerate(("plain0", "plain1")):
        stamp = hashlib.sha256(
            (pin + sha(weights / "models.json") + parent).encode()
        ).hexdigest()
        if action == "score":
            nets = network_files(weights, refs, bind, parent)
            heads = load_heads(weights, bind, parent, "cuda")
        allrows = []
        for start in range(0, 256, 16):
            path = out / f"{parent}-{start:03d}.json"
            block = m["rows"][start : start + 16]
            if action == "score" and not path.exists():
                rows = []
                for rec in block:
                    p = data / rec["file"]
                    if sha(p) != rec["sha256"]:
                        raise ValueError("Changed tested scene")
                    with np.load(p) as z:
                        rows.append(
                            dict(seed=rec["seed"], **score_layout(z, nets, heads))
                        )
                atomic_json(path, dict(stamp=stamp, rows=rows))
            saved = read(path)
            if (
                saved["stamp"] != stamp
                or [r["seed"] for r in saved["rows"]] != ids[start : start + 16]
            ):
                raise ValueError("Invalid scored block")
            allrows.extend(saved["rows"])
            if action == "score":
                print("scenes_done", 256 * i + len(allrows), flush=True)
        v = report(allrows, ids)
        p = out / f"{parent}-summary.json"
        if action == "score":
            atomic_json(p, v)
        elif read(p) != v:
            raise ValueError("Local bootstrap differs from cloud result")
        summaries[parent] = dict(passed=v["passed"], summary=sha(p))
    done = dict(
        parents=summaries,
        both_pass=all(v["passed"] for v in summaries.values()),
        models=sha(weights / "models.json"),
        panel=pin,
    )
    if action == "score":
        atomic_json(out / "complete.json", done)
    elif read(out / "complete.json") != done:
        raise ValueError("Aggregate decision mismatch")
    print(done)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("score", "audit"))
    for k in ("data", "weights", "refs", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    run(a.action, a.data, a.weights, a.refs, a.out)
