"""Evaluate the released 72M screened predictor and its two fixed-head controls."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch

from context_future_train import ContextResidual
from hidden_one_score import score_scene, summarize
from jepatrain.placement_eval import intervals
from jepatrain.reeval import load_run
from mixed_motion_train import MotionForecast
from paired_future_train import atomic_json
from parent_crosscheck import sha
from site_choice_score import trial_measures


METHODS = ("routed", "located", "varied")
CONDITIONS = {
    f"{phase}/{light}" for phase in ("early", "late") for light in ("lit", "unshadowed")
}


def comparison(rows):
    """Use paired layouts for all differences between frozen predictors."""
    out = {}
    for region in ("hidden", "open"):
        out[region] = {}
        for mode in rows[0][region]["routed"]:
            scored = {m: np.array([r[region][m][mode] for r in rows]) for m in METHODS}
            if mode == "visible":
                if not np.array_equal(scored["located"], scored["varied"]):
                    raise ValueError(
                        "Revealed candidate distances differ between component heads"
                    )
                selected = scored["located"]
            else:
                flags = np.array([r[region]["routes"][mode] for r in rows])
                if flags.dtype != np.bool_ or flags.shape != (len(rows), 3):
                    raise ValueError("Invalid per-query route choice")
                if (
                    mode.startswith("still_") or mode == "carry_then_covered"
                ) and flags.any():
                    raise ValueError("Movement detected on repeated cutoff")
                selected = np.where(
                    flags[:, :, None], scored["located"], scored["varied"]
                )
            if not np.array_equal(selected, scored["routed"]):
                raise ValueError(
                    "Routed score differs from the independently selected component"
                )
            metrics = {}
            for method, ds in scored.items():
                vals = trial_measures(ds)
                vals["balanced_presence"] = (
                    vals["incoming"] + vals["return_correct"]
                ) / 2
                metrics[method] = vals
            out[region][mode] = {
                "routed_minus_" + base: {
                    k: intervals(metrics["routed"][k] - metrics[base][k])
                    for k in ("incoming", "return_correct", "site", "balanced_presence")
                }
                for base in ("located", "varied")
            }
    return out


def load_weight(path, info, module, device):
    if sha(path) != info["sha256"]:
        raise ValueError(f"Changed checkpoint {path.name}")
    d = torch.load(path, map_location=device, weights_only=True)
    if (d["step"], d["stamp"]) != (100000, info["stamp"]):
        raise ValueError(f"Wrong checkpoint identity {path.name}")
    module.load_state_dict(d["head"], strict=True)
    return module.to(device).eval()


def run(data, weights, refs, out):
    specs = json.loads((weights / "weights.json").read_text())
    meta = json.loads((data / "manifest.json").read_text())
    pinned = json.loads(
        (
            Path(__file__).parent / "screened_confirmation/routing_inputs.json"
        ).read_text()
    )
    if any(
        specs[k] != pinned[k]
        for k in (
            "anchors",
            "parents",
            "located",
            "varied",
            "ordinary_manifest",
            "panel_manifest",
            "panel_archive",
        )
    ):
        raise ValueError("Different checkpoint or 71M/72M manifest than frozen scorer")
    rows = meta["rows"]
    if (
        specs["rule"] != "rgb_gt10_last3_outside_hopper"
        or specs["step"] != 100000
        or specs["panel_manifest"] != sha(data / "manifest.json")
        or set(specs["ordinary_gate"]) != {"plain0", "plain1"}
        or len({r["seed"] for r in rows}) != 256
        or len(rows) != 256
        or any(r["seed"] // 1000000 != 72 for r in rows)
    ):
        raise ValueError("Incompatible screened release")
    for gates in specs["ordinary_gate"].values():
        if set(gates) != CONDITIONS or any(v is not True for v in gates.values()):
            raise ValueError("Incomplete 71M double confirmation")
    stamp = hashlib.sha256(
        (sha(data / "manifest.json") + sha(weights / "weights.json")).encode()
    ).hexdigest()
    final = {}
    for index, arm in enumerate(("plain0", "plain1")):
        parent = refs / arm
        for filename, digest in specs["parents"][arm].items():
            if sha(parent / filename) != digest:
                raise ValueError("Changed frozen parent")
        enc, tgt, pred, step = load_run(str(parent), "weights_100000.pt", device="cuda")
        if step != 100000:
            raise ValueError("Wrong frozen parent step")
        models = tuple(v.eval() for v in (enc, tgt, pred))
        dim = json.loads((parent / "args.json").read_text())["dim"]
        anchor = load_weight(
            weights / f"{arm}-anchor.pt",
            specs["anchors"][arm],
            ContextResidual(dim),
            "cuda",
        )
        heads = {
            v: load_weight(
                weights / f"{arm}-{v}.pt",
                specs[v][arm],
                MotionForecast(dim, anchor),
                "cuda",
            )
            for v in ("located", "varied")
        }
        held = []
        for begin in range(0, 256, 16):
            dest = out / f"{arm}-{begin:03}.json"
            part = rows[begin : begin + 16]
            ids = [r["seed"] for r in part]
            if dest.exists():
                block = json.loads(dest.read_text())
                if block["stamp"] != stamp or [r["seed"] for r in block["rows"]] != ids:
                    raise ValueError("Resume identity")
            else:
                scored = []
                for row in part:
                    source = data / "scenes" / row["file"]
                    if sha(source) != row["sha256"]:
                        raise ValueError("Scene identity")
                    with np.load(source) as z:
                        r = {
                            name: score_scene(
                                z,
                                name,
                                models,
                                heads["located"],
                                anchor,
                                heads["varied"],
                            )
                            for name in ("open", "hidden")
                        }
                    scored.append(dict(seed=row["seed"], **r))
                block = dict(stamp=stamp, rows=scored)
                atomic_json(dest, block)
            held.extend(block["rows"])
            print("scenes_done", index * 256 + len(held), flush=True)
        final[arm] = {
            method: summarize(
                [{key: r[key][method] for key in ("hidden", "open")} for r in held]
            )
            for method in METHODS
        }
        final[arm]["paired"] = comparison(held)
        final[arm]["routing"] = {
            v: {
                k: np.mean([r[v]["routes"][k] for r in held], axis=0).tolist()
                for k in held[0][v]["routes"]
            }
            for v in ("open", "hidden")
        }
        if index and final[arm]["routing"] != final["plain0"]["routing"]:
            raise ValueError("RGB routing counts changed with pretrained parent")
        atomic_json(out / f"{arm}-summary.json", dict(stamp=stamp, results=final[arm]))
    atomic_json(
        out / "screened.json",
        dict(
            stamp=stamp,
            layouts=256,
            arms=final,
            both_routed_pass=all(x["routed"]["passes"] for x in final.values()),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "weights", "refs", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    run(a.data, a.weights, a.refs, a.out)
