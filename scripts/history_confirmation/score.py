"""Evaluate coherent and within-path shuffled corrections using the same clean inputs."""

import numpy as np
import torch
from hidden_one_score import windows
from jepatrain.placement_eval import scene
from mixed_motion_train import inputs
from screened_confirmation.routing import moving
from history_confirmation.common import canonical


@torch.inference_mode()
def score_item(
    z,
    stage,
    models,
    anchor,
    early,
    rest,
    corrections,
    history_grids,
    extra_corrections=None,
):
    """Inputs contain all three predictors' identical observations and clean candidate banks."""
    if set(corrections) != {"intact", "permuted"}:
        raise ValueError("Expected the two pre-registered training arms")
    if extra_corrections:
        if {"intact", "permuted", "starting"} & set(extra_corrections):
            raise ValueError("Duplicate correction")
        corrections = {**corrections, **extra_corrections}
    payload = stage == "payload"
    hidden = stage != "open"
    pre = "" if payload else ("hidden_" if hidden else "open_")
    args, fill = canonical(z, pre)
    q = args[pre + "queries"]
    if payload:
        if q.shape != (2, 2, 32, 128, 128, 3):
            raise ValueError("Invalid matched payload layout")
        q = q.reshape(4, *q.shape[-4:])
        args[pre + "queries"] = q
    elif q.shape != (3, 32, 128, 128, 3):
        raise ValueError("Invalid conventional three-route layout")
    hopper = args[pre + "hopper"]
    box = args[pre + "box"]
    keys = ("visible", "pre", "early", "still_early", "late", "still_late") + (
        ("carry_then_covered",) if hidden else ()
    )
    names = iter(keys)
    reps = {}
    grid = {}
    routes = {}

    def observed(frames):
        for k, fr in windows(frames, hidden):
            grid[k] = history_grids(fr)
            routes[k] = moving(fr, hopper)
            yield k, fr

    def capture(x, bank):
        reps[next(names)] = x
        reps["bank"] = bank
        return []

    scene(args, pre, *models, False, windows=observed, compare_candidates=capture)

    def distance(prediction):
        error = (prediction[:, None] - reps["bank"][None]).abs().mean(-1).mean(-1)
        d = error.reshape(len(q), 3, 4).mean(-1).cpu().numpy()
        return (d.reshape(2, 2, 3) if payload else d).tolist()

    visible = distance(reps["visible"])
    out = {k: {"visible": visible} for k in ("starting", *corrections)}
    previous = torch.get_float32_matmul_precision()
    device = reps["pre"].device
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    try:
        for name in keys[1:]:
            ref = (
                "pre"
                if name == "pre"
                else (
                    "still_early" if name in ("early", "still_early") else "still_late"
                )
            )
            mode = (
                "pre"
                if name == "pre"
                else ("still" if name.startswith("still_") else "movie")
            )
            x, g = inputs(
                {mode: reps[name], "pre": reps["pre"], "still": reps[ref]}, anchor, mode
            )
            x, g = x.to(device), g.to(device)
            fast = early(x, g)
            base = rest(x, g)
            choose = torch.as_tensor(routes[name], device=device)[:, None, None]
            out["starting"][name] = distance(torch.where(choose, fast, base))
            tokens = torch.as_tensor(np.flatnonzero(box), device=device)[None]
            feature = grid[name].to(device)[None]
            for arm, correct in corrections.items():
                delta = correct(feature, tokens)[0]
                if delta.shape != base.shape:
                    raise ValueError("Correction forecast shape differs from base")
                out[arm][name] = distance(torch.where(choose, fast, base + delta))
    finally:
        torch.set_float32_matmul_precision(previous)
    return dict(
        fill_rgb=fill.tolist(), routes={k: v.tolist() for k, v in routes.items()}, **out
    )
