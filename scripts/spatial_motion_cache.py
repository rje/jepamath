"""Cache frozen forecasts, true futures and input-only motion grids for the two matched arms."""

import json
from pathlib import Path
import numpy as np
import torch
from context_future_train import ContextResidual
from jepatrain.placement_eval import scene
from jepatrain.reeval import load_run
from mixed_motion_train import MotionForecast, inputs
from parent_crosscheck import sha, windows as early_windows
from phase_coverage import both_windows
from phase_routing import bank_distance, moving, restore, LIGHTS, MODES, PHASES
from spatial_motion import motion_energy, stack


@torch.inference_mode()
def cache_scene(z, prefix, fitting, models, anchor, heads, weight=None):
    data = {k: z[prefix + k] for k in ("queries", "box", "hopper", "ring")}
    data["alternatives"] = (
        np.empty((0, 4, 128, 128, 3), dtype=np.uint8)
        if fitting
        else z[prefix + "alternatives"]
    )
    names = ("visible", "movie", "still", "pre") + (
        () if fitting else ("late_movie", "late_still")
    )
    it = iter(names)
    reps = {}
    observed = {}

    def collect(x, bank):
        reps[next(it)] = x
        reps["bank"] = bank
        return []

    def windows(masked):
        for name, frames in early_windows(masked) if fitting else both_windows(masked):
            if not fitting or name == "movie":
                changed = moving(frames, data["hopper"])
                observed[name] = (
                    torch.from_numpy(changed),
                    motion_energy(frames) if changed.any() else None,
                )
            yield name, frames

    scene(data, "", *models, False, windows=windows, compare_candidates=collect)
    tok = torch.from_numpy(np.flatnonzero(data["box"]).astype(np.int64))
    bank = reps["bank"]
    visible = reps["visible"]
    device = visible.device
    old = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("high")
        records = {}
        for ph in ("early",) if fitting else PHASES:
            lead = "" if ph == "early" else "late_"
            views = {k: reps["pre" if k == "pre" else lead + k] for k in MODES}
            records[ph] = {}
            if not fitting:
                records[ph]["visible"] = bank_distance(visible, bank)
            for mode in ("movie",) if fitting else MODES:
                actual = "pre" if mode == "pre" else lead + mode
                changed, grid = observed[actual]
                x, g = inputs(views, anchor, mode)
                x, g = x.to(device), g.to(device)
                forecasts = {k: h(x, g) for k, h in heads.items()}
                routed = torch.where(
                    changed.to(device)[:, None, None],
                    forecasts["located"],
                    forecasts["varied"],
                )
                if fitting:
                    if (
                        weight is None
                        or len(weight) != len(tok)
                        or not np.isclose(weight.sum(), 1)
                        or min(weight) < 0
                    ):
                        raise ValueError("Invalid located training patch weights")
                    return dict(
                        base=routed.cpu(),
                        target=visible.cpu(),
                        weights=torch.from_numpy(weight.copy()),
                        tokens=tok,
                        moving=changed,
                        grids=grid if grid is not None else torch.zeros(3, 6, 16, 16),
                    )
                frozen = {
                    k: bank_distance(a, bank)
                    for k, a in {**forecasts, "routed": routed}.items()
                }
                records[ph][mode] = dict(
                    frozen=frozen,
                    moving=changed,
                    grids=grid,
                    base=routed.cpu() if changed.any() else None,
                )
        return dict(phases=records, bank=bank.cpu(), tokens=tok)
    finally:
        torch.set_float32_matmul_precision(old)


def prepare(data, ref, out, m, arm):
    for name, value in m["parents"][arm].items():
        if sha(ref / arm / name) != value:
            raise ValueError("Wrong parent")
    *nets, step = load_run(str(ref / arm), "weights_100000.pt", device="cuda")
    if step != 100000:
        raise ValueError("Wrong parent step")
    models = tuple(net.eval() for net in nets)
    dim = json.loads((ref / arm / "args.json").read_text())["dim"]
    anchor = restore(ContextResidual(dim), data / f"{arm}-anchor.pt", m["anchors"][arm])
    heads = {
        k: restore(MotionForecast(dim, anchor), data / f"{arm}-{k}.pt", m[k][arm])
        for k in ("located", "varied")
    }
    pending = []
    test = {light: [] for light in LIGHTS}
    with np.load(data / "weights.npz") as weights:
        for i, row in enumerate(m["rows"]):
            p = data / "scenes" / row["file"]
            if sha(p) != row["sha256"]:
                raise ValueError("Changed scene")
            with np.load(p) as z:
                if row["split"] == "fit":
                    w = weights[f"{row['seed']}_0"][0]
                    pending.append(cache_scene(z, "", True, models, anchor, heads, w))
                else:
                    for light in LIGHTS:
                        test[light].append(
                            cache_scene(z, light + "_", False, models, anchor, heads)
                        )
            if (i + 1) % 32 == 0:
                print("features", i + 1, flush=True)
    del nets, models, anchor, heads
    train = stack(pending, "cuda")
    del pending
    torch.cuda.empty_cache()
    return dim, train, test
