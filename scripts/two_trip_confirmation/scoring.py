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
def raw_score(
    z,
    models,
    anchor,
    located,
    rest,
    residual=None,
    *,
    make_views=views,
    windows=WINDOWS,
    bank_count=4,
):
    data, fill = canonical(z)
    if data["alternatives"].shape != (4 * bank_count, 4, 128, 128, 3):
        raise ValueError("Expected 4 physical jitter replicates of each ending")
    hopper = data["hopper"]
    tokens = np.flatnonzero(data["box"])
    if not len(tokens):
        raise ValueError("Empty native box")
    it = iter(windows)
    reps = {}
    routes = {}
    g = {}

    def observed(q):
        for name, frames in make_views(q):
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
        return error.reshape(4, bank_count, 4).mean(-1).cpu().tolist()

    out = {"visible": distance(reps["visible"])}
    device = reps["pre"].device
    prev = torch.get_float32_matmul_precision()
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    try:
        for name in windows[1:]:
            mode = "pre" if name == "pre" else ("still" if name == "still" else "movie")
            ref = "pre" if name == "pre" else "still"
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
            out[name] = distance(base)
    finally:
        torch.set_float32_matmul_precision(prev)
    return dict(
        scores=out,
        routes={k: v.tolist() for k, v in routes.items()},
        fill_rgb=fill.tolist(),
    )
