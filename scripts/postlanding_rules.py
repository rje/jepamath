"""Frozen raw-score inclusion, open qualification, hidden transfer and attribution rules."""

import hashlib
import json

import numpy as np
from jepatrain.placement_eval import intervals
from site_choice_score import trial_measures

ARMS = ("intact", "permuted", "starting")
PARENTS = ("plain0", "plain1")
WINDOWS = ("visible", "pre", "early", "still_early", "late", "still_late")
COUNT = 256


def identity(spec):
    return hashlib.sha256(
        json.dumps(spec, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def verify_checkpoint(saved, arm, treatment, stamp):
    if (saved["parent"], saved["treatment"], saved["step"], saved["stamp"]) != (
        arm,
        treatment,
        100000,
        stamp,
    ):
        raise ValueError(
            "Wrong parent, training arm, fit manifest or primary checkpoint"
        )


def verify_rows(rows):
    ids = [r["seed"] for r in rows]
    if len(ids) != COUNT or len(set(ids)) != COUNT:
        raise ValueError("Incomplete or duplicate 80M layouts")
    for c in range(4):
        chunk = rows[c * 64 : (c + 1) * 64]
        if not all(
            80000000 + c * 10000 <= r["seed"] < 80000000 + c * 10000 + 640
            and r["start"] == 1 + c // 2
            and r["hopper"] == ("left", "right")[c % 2]
            for r in chunk
        ):
            raise ValueError("Wrong 80M cell or discovery range")
    return ids


def analyze(rows, stage, ids):
    if [r["seed"] for r in rows] != ids or len(ids) != COUNT or len(set(ids)) != COUNT:
        raise ValueError(
            "Raw score identities or ordering do not match the frozen scene ledger"
        )
    if stage not in ("open", "opaque"):
        raise ValueError("Wrong confirmation stage")
    windows = WINDOWS + (("carry_then_covered",) if stage == "opaque" else ())
    raw = {k: {} for k in ARMS}
    estimates = {k: {} for k in ARMS}
    for method in ARMS:
        for win in windows:
            matrix = np.asarray([r[method][win] for r in rows])
            if matrix.shape != (COUNT, 3, 3) or not np.isfinite(matrix).all():
                raise ValueError("Invalid score matrix")
            if win == "visible":
                baseline = np.asarray([r["intact"][win] for r in rows])
                if not np.array_equal(matrix, baseline):
                    raise ValueError("Revealed targets differ across heads")
            vals = trial_measures(matrix)
            vals["balanced_presence"] = (vals["incoming"] + vals["return_correct"]) / 2
            if (
                stage == "opaque"
                and win == "still_late"
                and any(
                    not np.all(vals[k] == 0.5) for k in ("site", "balanced_presence")
                )
            ):
                raise ValueError("Route leak in opaque static late control")
            raw[method][win] = vals
            estimates[method][win] = {k: intervals(v) for k, v in vals.items()}
    paired = {}
    for method in ARMS:
        paired[method + "_late_minus_static"] = {
            k: intervals(raw[method]["late"][k] - raw[method]["still_late"][k])
            for k in ("incoming", "return_correct", "site", "balanced_presence")
        }
        if stage == "opaque":
            paired[method + "_late_minus_carry"] = {
                k: intervals(
                    raw[method]["late"][k] - raw[method]["carry_then_covered"][k]
                )
                for k in ("incoming", "return_correct", "site", "balanced_presence")
            }
    for other in ("permuted", "starting"):
        paired["intact_minus_" + other] = {
            k: intervals(raw["intact"]["late"][k] - raw[other]["late"][k])
            for k in ("incoming", "return_correct", "site", "balanced_presence")
        }
    gates = {}
    for method in ARMS:
        e = estimates[method]
        gates[method] = dict(
            revealed=min(t[1] for t in e["visible"]["site_by_route"]) > 0.75,
            incoming=e["late"]["incoming"][1] > 0.60,
            returned=e["late"]["return_correct"][1] > 0.60,
        )
        if stage == "open":
            gates[method]["site"] = min(t[1] for t in e["late"]["site_by_route"]) > 0.60
        else:
            gates[method]["history"] = (
                paired[method + "_late_minus_static"]["balanced_presence"][1] >= 0.10
            )
    attribution = {
        x: paired["intact_minus_" + x]["balanced_presence"][1] > 0
        for x in ("permuted", "starting")
    }
    return dict(
        estimates=estimates,
        paired=paired,
        gates=gates,
        intact_absolute=all(gates["intact"].values()),
        **(
            dict(attribution=attribution, attribution_pass=all(attribution.values()))
            if stage == "opaque"
            else {}
        ),
    )


def verify_block(block, proof, arm, stage, ordered_ids):
    if (block["proof"], block["parent"], block["stage"]) != (proof, arm, stage):
        raise ValueError(
            "Raw block uses a different trained system, panel, parent or stage"
        )
    if [r["seed"] for r in block["rows"]] != ordered_ids:
        raise ValueError("Partial score block uses different layouts")
