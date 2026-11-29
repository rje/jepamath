"""Score two fixed experts and their observed-motion router on fresh ordinary movies."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from context_future_train import ContextResidual
from jepatrain.placement_eval import scene
from jepatrain.reeval import load_run
from mixed_motion_train import MotionForecast, inputs
from paired_future_train import atomic_json
from parent_crosscheck import sha
from phase_coverage import both_windows

METHODS = ("located", "varied", "routed")
PHASES = ("early", "late")
LIGHTS = ("lit", "unshadowed")
MODES = ("movie", "still", "pre")


def moving(frames, hopper):
    """One decision per query on its observed RGB suffix, independent of candidates."""
    if (
        frames.dtype != np.uint8
        or frames.shape[1:] != (20, 128, 128, 3)
        or hopper.shape != (128, 128)
        or hopper.dtype != np.bool_
    ):
        raise ValueError(
            "Expected RGB uint8 20x128x128 windows and boolean hopper mask"
        )
    delta = np.abs(np.diff(frames[:, -3:].astype(np.int16), axis=1))
    return ((delta > 10).any(axis=(1, 4)) & ~hopper[None]).any(axis=(1, 2))


def bank_distance(forecast, bank):
    return (
        (forecast[:, None] - bank[None])
        .abs()
        .mean(-1)
        .mean(-1)
        .reshape(3, 3, 4)
        .mean(-1)
        .cpu()
        .tolist()
    )


@torch.inference_mode()
def score_one(z, light, models, anchor, heads):
    prefix = light + "_"
    hopper = z[prefix + "hopper"]
    reps, flags = {}, {}
    names = iter(("visible", "movie", "still", "pre", "late_movie", "late_still"))

    def observe(masked):
        for name, frames in both_windows(masked):
            flags[name] = moving(frames, hopper)
            yield name, frames

    def collect(x, bank):
        reps[next(names)] = x
        reps["bank"] = bank
        return []

    scene(z, prefix, *models, False, windows=observe, compare_candidates=collect)
    previous = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("high")
        out, routes = {k: {} for k in METHODS}, {}
        for phase in PHASES:
            prefix = "" if phase == "early" else "late_"
            views = {
                mode: reps[prefix + mode] if mode != "pre" else reps["pre"]
                for mode in MODES
            }
            for method in METHODS:
                out[method][phase] = {
                    "visible": bank_distance(reps["visible"], reps["bank"])
                }
            routes[phase] = {}
            for mode in MODES:
                selected = flags[prefix + mode if mode != "pre" else "pre"]
                routes[phase][mode] = selected.tolist()
                x, g = inputs(views, anchor, mode)
                pred = {
                    name: model(x.to(reps["bank"].device), g.to(reps["bank"].device))
                    for name, model in heads.items()
                }
                choice = torch.as_tensor(selected, device=reps["bank"].device)[
                    :, None, None
                ]
                pred["routed"] = torch.where(choice, pred["located"], pred["varied"])
                for method, forecast in pred.items():
                    out[method][phase][mode] = bank_distance(forecast, reps["bank"])
        return out, routes
    finally:
        torch.set_float32_matmul_precision(previous)


def restore(model, file, spec):
    if sha(file) != spec["sha256"]:
        raise ValueError("Changed model file")
    saved = torch.load(file, map_location="cpu", weights_only=True)
    if saved["step"] != 100000 or saved["stamp"] != spec["stamp"]:
        raise ValueError("Incorrect checkpoint identity or step")
    model.load_state_dict(saved["head"], strict=True)
    return model.cuda().eval()


def run(data, refs, out):
    manifest = data / "manifest.json"
    m = json.loads(manifest.read_text())
    stamp = sha(manifest)
    rows = m["rows"]
    if (
        len(rows) != 256
        or len({r["seed"] for r in rows}) != 256
        or any(r["seed"] // 1000000 != 71 for r in rows)
    ):
        raise ValueError("Incorrect layout inventory")
    for i, arm in enumerate(("plain0", "plain1")):
        ref = refs / arm
        for f, h in m["parents"][arm].items():
            if sha(ref / f) != h:
                raise ValueError("Wrong parent")
        *nets, step = load_run(str(ref), "weights_100000.pt", device="cuda")
        if step != 100000:
            raise ValueError("Wrong parent step")
        models = tuple(model.eval() for model in nets)
        dim = json.loads((ref / "args.json").read_text())["dim"]
        anchor = restore(
            ContextResidual(dim), data / f"{arm}-anchor.pt", m["anchors"][arm]
        )
        heads = {
            k: restore(MotionForecast(dim, anchor), data / f"{arm}-{k}.pt", m[k][arm])
            for k in ("located", "varied")
        }
        scores = {
            k: {
                p: {l: {v: [] for v in ("visible", *MODES)} for l in LIGHTS}
                for p in PHASES
            }
            for k in METHODS
        }
        flags = {p: {l: {v: [] for v in MODES} for l in LIGHTS} for p in PHASES}
        for j, row in enumerate(rows):
            path = data / "scenes" / row["file"]
            if sha(path) != row["sha256"]:
                raise ValueError("Changed scene")
            with np.load(path) as z:
                for light in LIGHTS:
                    scored, used = score_one(z, light, models, anchor, heads)
                    for p in PHASES:
                        for mode in MODES:
                            flags[p][light][mode].append(used[p][mode])
                        for k in METHODS:
                            for mode, d in scored[k][p].items():
                                scores[k][p][light][mode].append(d)
            if (j + 1) % 16 == 0:
                print("scenes_done", 256 * i + j + 1, flush=True)
        atomic_json(
            out / f"{arm}.json",
            dict(parent=arm, stamp=stamp, scenes=scores, routes=flags),
        )
    atomic_json(
        out / "complete.json",
        dict(stamp=stamp, parents=["plain0", "plain1"], layouts=256, step=100000),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "refs", "out"):
        parser.add_argument(k, type=Path)
    a = parser.parse_args()
    run(a.data, a.refs, a.out)
