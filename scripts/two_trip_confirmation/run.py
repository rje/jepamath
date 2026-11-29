"""Score one qualifying family on an independently fingerprinted two-trip panel and replay every decision."""

import argparse
from pathlib import Path
import numpy as np
import torch
from context_future_train import ContextResidual
from jepatrain.reeval import load_run
from mixed_motion_train import MotionForecast
from paired_future_train import atomic_json
from parent_crosscheck import sha
from postlanding_rules import PARENTS, identity, verify_block
from postlanding_score import head, read
from payload_history import HistoryCorrection
from two_trip_confirmation.rules import summarize, verify_rows
from two_trip_confirmation.scoring import raw_score


def networks(weights, spec, arm, refs):
    root = refs / arm
    if any(sha(root / f) != d for f, d in spec["parents"][arm].items()):
        raise ValueError("Different JEPA parent")
    enc, tgt, pred, step = load_run(str(root), "weights_100000.pt", device="cuda")
    dim = read(root / "args.json")["dim"]
    if step != 100000:
        raise ValueError("Incorrect parent milestone")
    anchor = head(
        weights, f"{arm}-anchor.pt", spec["anchors"][arm], ContextResidual(dim), arm
    )
    located = head(
        weights,
        f"{arm}-located.pt",
        spec["located"][arm],
        MotionForecast(dim, anchor),
        arm,
    )
    rest = head(
        weights,
        f"{arm}-rest.pt",
        spec["rest"][arm],
        MotionForecast(dim, anchor),
        arm,
        "intact" if spec["family"] == "direct" else None,
    )
    residual = None
    if spec["family"] == "history":
        for f, d in spec["code_sha256"].items():
            if sha(Path(__file__).resolve().parents[1] / f) != d:
                raise ValueError("Different trained inference module")
        p = weights / f"{arm}-true.pt"
        if sha(p) != spec["true"][arm]["sha256"]:
            raise ValueError("Changed coherent residual head")
        d = torch.load(p, map_location="cpu", weights_only=True)
        if (d["parent"], d["arm"], d["stamp"], d["step"]) != (
            arm,
            "true",
            spec["true"][arm]["stamp"],
            100000,
        ):
            raise ValueError("Wrong source family")
        residual = HistoryCorrection(dim)
        residual.load_state_dict(d["head"], strict=True)
        residual.cuda().eval()
    return (enc.eval(), tgt.eval(), pred.eval()), anchor, located, rest, residual


def run(action, family, weights, data, refs, out):
    spec = read(weights / "models.json")
    panel = data / "manifest.json"
    m = read(panel)
    pin = read(Path(__file__).with_name("frozen-90m.json"))
    ids = verify_rows(m["rows"])
    if (
        spec["registration"] != "8b1c51a"
        or spec["family"] != family
        or spec["step"] != 100000
        or spec["panels"] != pin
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
                        part.append(dict(seed=r["seed"], **raw_score(z, *args)))
                atomic_json(
                    blockfile, dict(proof=proof, parent=arm, stage=family, rows=part)
                )
            b = read(blockfile)
            verify_block(b, proof, arm, family, ids[begin : begin + 16])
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
    p.add_argument("family", choices=["direct", "history"])
    for key in ["weights", "data", "refs", "out"]:
        p.add_argument(key, type=Path)
    a = p.parse_args()
    run(a.action, a.family, a.weights, a.data, a.refs, a.out)
