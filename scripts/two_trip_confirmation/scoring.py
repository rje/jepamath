"""Candidate-independent native forecasts after two physical trips within the original 20-frame context."""

import numpy as np
import torch
from history_confirmation.common import canonical
from jepatrain.placement_eval import scene
from mixed_motion_train import inputs
from payload_history import history_grids, corrected_forecast
from screened_confirmation.routing import moving

WINDOWS = ("visible", "pre", "late", "still", "second_only", "first_only")
INDICES = np.arange(12, 51, 2)


def views(q):
    if q.shape != (4, 56, 128, 128, 3) or q.dtype != np.uint8:
        raise ValueError("Expected 4 matched physical histories and 56 RGB frames")
    full = q[:, INDICES]
    still = np.repeat(q[:, 50:51], len(INDICES), axis=1)
    yield "pre", q[:, np.arange(20) % 4]
    yield "late", full
    yield "still", still
    for name, keep in [("second_only", INDICES >= 26), ("first_only", INDICES < 26)]:
        part = still.copy()
        part[:, keep] = full[:, keep]
        yield name, part


@torch.inference_mode()
def raw_score(z, models, anchor, located, rest, residual=None, *, eventwise=False):
    data, fill = canonical(z)
    if data["alternatives"].shape != (16, 4, 128, 128, 3):
        raise ValueError("Expected 4 physical jitter replicates of each ending")
    hopper = data["hopper"]
    tokens = np.flatnonzero(data["box"])
    if not len(tokens):
        raise ValueError("Empty native box")
    event_refs = {"first_event": "first_reference", "second_event": "second_reference"}
    order = WINDOWS + tuple(name for pair in event_refs.items() for name in pair) if eventwise else WINDOWS
    it = iter(order)
    same_anchor = {}
    reps = {}
    routes = {}
    g = {}

    def observed(q):
        def all_views():
            yield from views(q)
            if eventwise:
                for offset, (name, ref_name) in zip((7, 29), event_refs.items(), strict=True):
                    indices = np.r_[np.arange(offset, offset + 19), offset + 18]
                    frames = q[:, indices]
                    missing = 1 if name == "first_event" else 2
                    if not np.array_equal(frames, frames[np.arange(4) ^ missing]):
                        raise ValueError("Isolated trip depends on the omitted load")
                    end = frames[:, -1:]
                    if not np.array_equal(end, np.repeat(end[:1], 4, axis=0)):
                        raise ValueError("Per-event anchor varies with load")
                    same_anchor[name] = bool(np.array_equal(end, q[:, 50:51]))
                    yield name, frames
                    yield ref_name, np.repeat(end, 20, axis=1)

        for name, frames in all_views():
            routes[name] = moving(frames, hopper)
            if residual is not None:
                g[name] = history_grids(frames)
            yield name, frames

    def collect(x, bank):
        reps[next(it)] = x
        reps["bank"] = bank
        return []

    scene(data, "", *models, False, windows=observed, compare_candidates=collect)

    def distance(prediction):
        error = (prediction[:, None] - reps["bank"][None]).abs().mean(-1).mean(-1)
        return error.reshape(4, 4, 4).mean(-1).cpu().tolist()

    out = {"visible": distance(reps["visible"])}
    device = reps["pre"].device
    prev = torch.get_float32_matmul_precision()
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    try:
        predictions = {}
        for name in order[1:]:
            if name in event_refs.values():
                continue
            mode = "pre" if name == "pre" else ("still" if name == "still" else "movie")
            ref = "pre" if name == "pre" else event_refs.get(name, "still")
            x, glob = inputs(
                {mode: reps[name], "pre": reps["pre"], "still": reps[ref]}, anchor, mode
            )
            x, glob = x.to(device), glob.to(device)
            moving_obs = torch.as_tensor(routes[name], device=device)
            base = torch.where(
                moving_obs[:, None, None], located(x, glob), rest(x, glob)
            )
            if residual is not None:
                base = corrected_forecast(
                    base[None],
                    moving_obs[None],
                    g[name].to(device)[None],
                    torch.as_tensor(tokens, device=device)[None],
                    residual,
                )[0]
            predictions[name] = base
            out[name] = distance(base)
        if eventwise:
            first, second = (predictions[k] for k in event_refs)
            static = predictions["still"]
            out["sum"] = distance(static + (first - static) + (second - static))
            out["midpoint"] = distance((first + second) / 2)
    finally:
        torch.set_float32_matmul_precision(prev)
    return dict(
        scores=out,
        routes={k: v.tolist() for k, v in routes.items()},
        fill_rgb=fill.tolist(),
        **({"same_anchor": same_anchor} if eventwise else {}),
    )
