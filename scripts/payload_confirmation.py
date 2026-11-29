"""Evaluate the previously qualified direct-screened models on matched loaded/empty claw paths."""

import argparse
from pathlib import Path

import numpy as np

from context_future_train import ContextResidual
from empty_claw_results import summarize
from hidden_one_score import score_scene
from jepatrain.reeval import load_run
from mixed_motion_train import MotionForecast
from paired_future_train import atomic_json
from parent_crosscheck import sha
from postlanding_rules import PARENTS, identity, verify_block
from postlanding_score import head, read


PANEL = "851257ada56ace10e0800f1325cffd81eb8a0170886d1ad24b47592ea069d783"
PROTOCOL = "367307e654449661514a7e91afa56ca61461b916f311e9a3a0bc9a299791c68b"
WINDOWS = ("visible", "pre", "early", "late", "still_late")


def score_item(z, models, anchor, located, intact):
    q = z["queries"]
    if q.shape != (2, 2, 32, 128, 128, 3):
        raise ValueError("Expected loaded and empty movies along each of two paths")
    inputs = {"hidden_" + k: z[k] for k in ("alternatives", "box", "ring", "hopper")}
    inputs["hidden_queries"] = q.reshape(4, *q.shape[2:])
    scores = score_scene(
        inputs, "hidden", models, located, anchor, rest_heads={"intact": intact}
    )
    return {
        win: np.asarray(scores["intact"][win]).reshape(2, 2, 3).tolist()
        for win in WINDOWS
    }


def check_gate(release, weights):
    if (
        release["models"] != identity(weights)
        or weights["study"] != "73M-fit-only-for-80M"
        or weights["registration"] != "a7c0a86"
    ):
        raise ValueError("Model provenance differs from the frozen 80M experiment")
    for stage, keys in (
        ("open", {"revealed", "site", "incoming", "returned"}),
        ("opaque", {"revealed", "incoming", "returned", "history"}),
    ):
        record = release[stage]
        if (
            record["stage"] != stage
            or record["models"] != release["models"]
            or not record["intact_both_pass"]
        ):
            raise ValueError(f"Missing replicated {stage} qualification")
        for parent in PARENTS:
            evidence = record["parents"][parent]
            if (
                set(evidence["gates"]) != keys
                or not all(evidence["gates"].values())
                or len(evidence["raw_block_hashes"]) != 16
            ):
                raise ValueError(f"Unqualified {stage} scores for {parent}")


def run(data, weights, refs, release_dir, out):
    manifest = read(data / "manifest.json")
    spec = read(weights / "weights.json")
    release = read(release_dir / "release.json")
    check_gate(release, spec)
    if sha(data / "manifest.json") != PANEL or manifest["protocol_sha256"] != PROTOCOL:
        raise ValueError("Different 79M panel or registered rules")
    rows = manifest["rows"]
    ids = [r["seed"] for r in rows]
    if len(ids) != 256 or len(set(ids)) != 256:
        raise ValueError("Incomplete 79M panel")
    answers = {}
    for i, arm in enumerate(PARENTS):
        root = refs / arm
        if any(sha(root / key) != value for key, value in spec["parents"][arm].items()):
            raise ValueError("Pretrained JEPA provenance mismatch")
        enc, tgt, pred, k = load_run(str(root), "weights_100000.pt", device="cuda")
        if k != 100000:
            raise ValueError("Wrong JEPA step")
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
        intact = head(
            weights,
            f"{arm}-intact.pt",
            spec["intact"][arm],
            MotionForecast(dim, anchor),
            arm,
            "intact",
        )
        stamp = identity(
            dict(
                panel=PANEL,
                protocol=PROTOCOL,
                model=identity(spec),
                release=identity(release),
                parent=arm,
            )
        )
        result = []
        for begin in range(0, len(rows), 16):
            path = out / f"{arm}-{begin:03}.json"
            if path.exists():
                block = read(path)
            else:
                part = []
                for rec in rows[begin : begin + 16]:
                    p = data / rec["file"]
                    if sha(p) != rec["sha256"]:
                        raise ValueError("Changed stimulus")
                    with np.load(p) as z:
                        part.append(
                            dict(
                                seed=rec["seed"],
                                scores=score_item(z, models, anchor, located, intact),
                            )
                        )
                block = dict(proof=stamp, parent=arm, stage="payload", rows=part)
                atomic_json(path, block)
            verify_block(block, stamp, arm, "payload", ids[begin : begin + 16])
            result.extend(block["rows"])
            print("scenes_done", i * 256 + len(result), flush=True)
        stats = summarize({win: [r["scores"][win] for r in result] for win in WINDOWS})
        atomic_json(
            out / f"{arm}-summary.json", dict(proof=stamp, parent=arm, summary=stats)
        )
        answers[arm] = stats["passed"]
    atomic_json(
        out / "complete.json",
        dict(
            panel=PANEL,
            models=identity(spec),
            passed=answers,
            both_pass=all(answers.values()),
            previous_learned_gain_both=release["learned_gain_both"],
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "weights", "refs", "release", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.data, args.weights, args.refs, args.release, args.out)
