"""Run or independently reconstruct the 82M/83M primary comparison from per-layout distances."""

import argparse
from pathlib import Path
import torch
from context_future_train import ContextResidual
from mixed_motion_train import MotionForecast
from jepatrain.reeval import load_run
from paired_future_train import atomic_json
from parent_crosscheck import sha
from postlanding_rules import PARENTS, identity, verify_block
from postlanding_score import read, head
from history_confirmation.rules import analyze_history
from history_confirmation.common import verify_rows
from history_confirmation.score import score_item
import numpy as np


def validate(spec, panel, stage):
    meta = read(panel)
    pinfile = Path(__file__).with_name("frozen-inputs.json")
    pin = read(pinfile)
    if spec["input_lock"] != sha(pinfile) or spec["panels"] != pin["panels"]:
        raise ValueError("Registration and data inventory differ")
    if (
        spec["study"] != "81M-loaded-history"
        or spec["step"] != 100000
        or sha(panel) != spec["panels"][stage]
    ):
        raise ValueError("Different score-stage data or source weights")
    ids = verify_rows(meta["rows"], 82 if stage == "payload" else 83)
    if identity(ids) != pin["ordered_layouts"][stage]:
        raise ValueError("Held layout order differs from registration")
    return meta, ids


def proof(spec, meta, stage, arm):
    return identity(
        dict(models=identity(spec), manifest=identity(meta), parent=arm, stage=stage)
    )


def released(spec, ticket, ids):
    if ticket is None:
        raise ValueError("Missing raw 83M open-stage release")
    r = read(ticket / "open83.json")
    if (
        r["stage"] != "open"
        or r["models"] != identity(spec)
        or r["manifest"] != spec["panels"]["open"]
        or r["layout_ids"] != identity(ids)
        or r["intact_both_pass"] is not True
        or set(r["parents"]) != set(PARENTS)
    ):
        raise ValueError("Wrong 83M open release")
    for p in r["parents"].values():
        if (
            p["gates"]
            != {"revealed": True, "site": True, "incoming": True, "returned": True}
            or len(p["raw_sha256"]) != 16
            or not p["summary_sha256"]
        ):
            raise ValueError("Incomplete successful conventional qualification")


def load(arm, spec, w, refs):
    from payload_history import HistoryCorrection

    for f, digest in spec["code_sha256"].items():
        if sha(Path(__file__).resolve().parents[1] / f) != digest:
            raise ValueError("Inference module differs from trained implementation")
    parent = refs / arm
    if any(sha(parent / name) != v for name, v in spec["parents"][arm].items()):
        raise ValueError("Other source JEPA")
    enc, tgt, pred, step = load_run(str(parent), "weights_100000.pt", device="cuda")
    if step != 100000:
        raise ValueError("Parent milestone")
    dim = read(parent / "args.json")["dim"]
    anchor = head(
        w, f"{arm}-anchor.pt", spec["anchors"][arm], ContextResidual(dim), arm
    )
    located = head(
        w, f"{arm}-located.pt", spec["located"][arm], MotionForecast(dim, anchor), arm
    )
    rest = head(
        w, f"{arm}-rest.pt", spec["rest"][arm], MotionForecast(dim, anchor), arm
    )
    heads = {}
    for name, treatment in [("intact", "true"), ("permuted", "swapped")]:
        p = w / f"{arm}-{treatment}.pt"
        record = spec[treatment][arm]
        if sha(p) != record["sha256"]:
            raise ValueError("Incorrect 81M residual weight")
        d = torch.load(p, map_location="cpu", weights_only=True)
        if (
            d["stamp"] != record["stamp"]
            or d["step"] != 100000
            or d["arm"] != treatment
            or d["parent"] != arm
        ):
            raise ValueError("Incorrect 81M residual identity")
        model = HistoryCorrection(dim)
        model.load_state_dict(d["head"], strict=True)
        heads[name] = model.cuda().eval()
    return tuple(n.eval() for n in (enc, tgt, pred)), anchor, located, rest, heads


def run(st, stage, weights, data, refs, out, release=None):
    spec = read(weights / "models.json")
    panel = data / "manifest.json"
    meta, ids = validate(spec, panel, stage)
    if stage == "opaque":
        released(spec, release, ids)
    if st == "score":
        from payload_history import history_grids
    result = {}
    parents = {}
    for ix, arm in enumerate(PARENTS):
        stamp = proof(spec, meta, stage, arm)
        if st == "score":
            args = load(arm, spec, weights, refs)
        rows = []
        hashes = []
        for begin in range(0, 256, 16):
            file = out / f"{arm}-{begin:03}.json"
            if not file.exists() and st == "score":
                part = []
                for record in meta["rows"][begin : begin + 16]:
                    p = data / record["file"]
                    if sha(p) != record["sha256"]:
                        raise ValueError("Changed confirmation data")
                    with np.load(p) as z:
                        part.append(
                            dict(
                                seed=record["seed"],
                                **score_item(z, stage, *args, history_grids),
                            )
                        )
                atomic_json(file, dict(stage=stage, parent=arm, proof=stamp, rows=part))
            b = read(file)
            verify_block(b, stamp, arm, stage, ids[begin : begin + 16])
            rows.extend(b["rows"])
            hashes.append(sha(file))
            if st == "score":
                print("scenes_done", ix * 256 + len(rows), flush=True)
        stats = analyze_history(rows, stage, ids)
        result[arm] = stats
        report = out / f"{arm}-summary.json"
        report_data = dict(proof=stamp, parent=arm, stage=stage, summary=stats)
        if st == "score":
            atomic_json(report, report_data)
        elif read(report) != report_data:
            raise ValueError("Summary differs from raw rows")
        parents[arm] = dict(
            gates=stats["by_method"]["intact"]["criteria"]
            if stage == "payload"
            else stats["gates"]["intact"],
            raw_sha256=hashes,
            summary_sha256=sha(report),
        )
    done = dict(
        models=identity(spec),
        manifest=sha(panel),
        stage=stage,
        layout_ids=identity(ids),
        parents=parents,
        intact_both_pass=all(v["intact_absolute"] for v in result.values()),
    )
    if stage == "payload":
        done["attribution_both_pass"] = all(
            v["attribution_pass"] for v in result.values()
        )
    if st == "score":
        atomic_json(out / "complete.json", done)
    else:
        if read(out / "complete.json") != done:
            raise ValueError("Completion differs from local audit")
        if stage == "open" and done["intact_both_pass"]:
            release.mkdir(exist_ok=True)
            atomic_json(release / "open83.json", done)
    return done


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["score", "audit"])
    p.add_argument("stage", choices=["payload", "open", "opaque"])
    for name in ("weights", "data", "refs", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--release", type=Path)
    a = p.parse_args()
    print(run(a.action, a.stage, a.weights, a.data, a.refs, a.out, a.release))
