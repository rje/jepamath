"""Score one isolated stage of the preregistered 80M direct-experience experiment."""

import argparse
import json
from pathlib import Path
import numpy as np
import torch
from context_future_train import ContextResidual
from hidden_one_score import score_scene
from jepatrain.reeval import load_run
from mixed_motion_train import MotionForecast
from paired_future_train import atomic_json
from parent_crosscheck import sha
from postlanding_rules import (
    PARENTS,
    analyze,
    identity,
    verify_block,
    verify_checkpoint,
    verify_rows,
)


def read(path):
    return json.loads(path.read_text())


def proof_for(spec, meta, stage, arm):
    return identity(
        dict(
            stage=stage,
            parent=arm,
            models=identity(spec),
            panel=identity(meta),
            checkpoints={
                k: spec[k][arm]["sha256"]
                for k in ("intact", "permuted", "varied", "anchors", "located")
            },
        )
    )


def verify_open_release(release, spec, meta):
    rec = read(release / "release.json")
    if (
        rec["stage"] != "open"
        or rec["intact_both_pass"] is not True
        or rec["models"] != identity(spec)
        or rec["paired_manifest"] != meta["paired_manifest"]
        or rec["layout_ids"] != identity(verify_rows(meta["rows"]))
        or rec["open_manifest"] != spec["panel_manifests"]["open"]
        or set(rec["parents"]) != set(PARENTS)
    ):
        raise ValueError("Incorrect open-stage release identity")
    for arm in PARENTS:
        p = rec["parents"][arm]
        if set(p["gates"]) != {"revealed", "site", "incoming", "returned"} or any(
            v is not True for v in p["gates"].values()
        ):
            raise ValueError("Open-stage absolute endpoints missed")
        if len(p["raw_block_hashes"]) != 16 or len(p["summary_sha256"]) != 64:
            raise ValueError("Missing open evidence")
    return rec


def head(weights, file, spec, module, arm, method=None):
    p = weights / file
    if sha(p) != spec["sha256"]:
        raise ValueError("Changed frozen head")
    saved = torch.load(p, map_location="cpu", weights_only=True)
    if method is not None:
        verify_checkpoint(saved, arm, method, spec["stamp"])
    if saved["step"] != 100000 or saved["stamp"] != spec["stamp"]:
        raise ValueError("Incorrect frozen source head stamp or step")
    module.load_state_dict(saved["head"], strict=True)
    return module.cuda().eval()


def run(data, weights, refs, out, stage, release=None):
    meta = read(data / "manifest.json")
    spec = read(weights / "weights.json")
    if (
        meta["stage"] != stage
        or spec["study"] != "73M-fit-only-for-80M"
        or spec["registration"] != "a7c0a86"
        or spec["panel_manifests"][stage] != sha(data / "manifest.json")
    ):
        raise ValueError("Wrong stage, predictor or panel identity")
    layouts = meta["rows"]
    ids = verify_rows(layouts)
    if stage == "opaque":
        verify_open_release(release, spec, meta)
    final = {}
    view = "open" if stage == "open" else "hidden"
    keys = {
        view + "_" + k
        for k in ("queries", "box", "hopper", "ring", "alternatives", "union")
    }
    for index, arm in enumerate(PARENTS):
        proof = proof_for(spec, meta, stage, arm)
        root = refs / arm
        if any(sha(root / key) != value for key, value in spec["parents"][arm].items()):
            raise ValueError("Changed pretrained JEPA")
        enc, tgt, pred, k = load_run(str(root), "weights_100000.pt", device="cuda")
        assert k == 100000
        models = tuple(net.eval() for net in (enc, tgt, pred))
        dim = read(root / "args.json")["dim"]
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
        rests = {
            "starting": head(
                weights,
                f"{arm}-varied.pt",
                spec["varied"][arm],
                MotionForecast(dim, anchor),
                arm,
            )
        }
        for method in ("intact", "permuted"):
            rests[method] = head(
                weights,
                f"{arm}-{method}.pt",
                spec[method][arm],
                MotionForecast(dim, anchor),
                arm,
                method,
            )
        rows = []
        for begin in range(0, 256, 16):
            file = out / f"{arm}-{begin:03}.json"
            if file.exists():
                block = read(file)
            else:
                part = []
                for item in layouts[begin : begin + 16]:
                    p = data / item["file"]
                    if sha(p) != item["sha256"]:
                        raise ValueError("Changed single-view scene")
                    with np.load(p) as z:
                        if set(z.files) != keys:
                            raise ValueError("Wrong stage or unexpected view fields")
                        scored = score_scene(
                            z, view, models, located, anchor, rest_heads=rests
                        )
                    part.append(dict(seed=item["seed"], **scored))
                block = dict(proof=proof, parent=arm, stage=stage, rows=part)
                atomic_json(file, block)
            verify_block(block, proof, arm, stage, ids[begin : begin + 16])
            rows += block["rows"]
            print("scenes_done", index * 256 + len(rows), flush=True)
        summary = analyze(rows, stage, ids)
        final[arm] = summary
        atomic_json(
            out / f"{arm}-summary.json",
            dict(proof=proof, parent=arm, stage=stage, summary=summary),
        )
    atomic_json(
        out / "complete.json",
        dict(
            models=identity(spec),
            manifest=sha(data / "manifest.json"),
            stage=stage,
            layouts=256,
            intact_both_pass=all(x["intact_absolute"] for x in final.values()),
            **(
                dict(
                    attribution_both_pass=all(
                        x["attribution_pass"] for x in final.values()
                    )
                )
                if stage == "opaque"
                else {}
            ),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "weights", "refs", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("stage", choices=("open", "opaque"))
    p.add_argument("--release", type=Path)
    a = p.parse_args()
    run(a.data, a.weights, a.refs, a.out, a.stage, a.release)
