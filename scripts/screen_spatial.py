"""Independent 78M screened study of the repaired and original routed predictions."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from context_future_train import ContextResidual
from hidden_one_score import summarize, windows
from jepatrain.placement_eval import intervals, scene
from jepatrain.reeval import load_run
from mixed_motion_train import MotionForecast, inputs
from paired_future_train import atomic_json
from parent_crosscheck import sha
from phase_routing import bank_distance, moving, restore
from screen_spatial_staging.bind import FROZEN
from site_choice_score import trial_measures
from spatial_motion import SpatialCorrection, motion_energy


@torch.inference_mode()
def score(z, env, models, anchor, heads, correction):
    pref = env + "_"
    hidden = env == "hidden"
    hopper = z[pref + "hopper"]
    names = ["visible", "pre", "early", "still_early", "late", "still_late"] + (
        ["carry_then_covered"] if hidden else []
    )
    it = iter(names)
    reps = {}
    flags = {}
    grids = {}

    def collect(x, bank):
        reps[next(it)] = x
        reps["bank"] = bank
        return []

    def observed(q):
        for key, f in windows(q, hidden):
            flags[key] = moving(f, hopper)
            if flags[key].any():
                grids[key] = motion_energy(f)
            yield key, f

    scene(z, pref, *models, False, windows=observed, compare_candidates=collect)
    bank = reps["bank"]
    device = bank.device
    tokens = torch.from_numpy(np.flatnonzero(z[pref + "box"])).to(device)[None]
    revealed = bank_distance(reps["visible"], bank)
    out = {name: {"visible": revealed} for name in ("routed", "aligned")}
    old = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("high")
        for key in names[1:]:
            mode = (
                "pre"
                if key == "pre"
                else ("still" if key.startswith("still_") else "movie")
            )
            ref = (
                "pre"
                if key == "pre"
                else (
                    "still_early" if key in ("early", "still_early") else "still_late"
                )
            )
            feats = {mode: reps[key], "still": reps[ref], "pre": reps["pre"]}
            x, g = inputs(feats, anchor, mode)
            x, g = x.to(device), g.to(device)
            select = torch.as_tensor(flags[key], device=device)[:, None, None]
            located = heads["located"](x, g)
            varied = heads["varied"](x, g)
            routed = torch.where(select, located, varied)
            aligned = (
                routed
                if key not in grids
                else torch.where(
                    select,
                    located + correction(grids[key][None].to(device), tokens, False)[0],
                    varied,
                )
            )
            out["routed"][key] = bank_distance(routed, bank)
            out["aligned"][key] = bank_distance(aligned, bank)
    finally:
        torch.set_float32_matmul_precision(old)
    out["routes"] = {k: v.tolist() for k, v in flags.items()}
    return out


def comparisons(items):
    result = {}
    for env in ("open", "hidden"):
        result[env] = {}
        for mode in items[0][env]["aligned"]:
            a, b = (
                np.asarray([v[env][m][mode] for v in items])
                for m in ("aligned", "routed")
            )
            if mode == "visible":
                sel = np.zeros(a.shape[:2], dtype=bool)
            else:
                sel = np.asarray([v[env]["routes"][mode] for v in items])
            if sel.shape != (256, 3) or not np.array_equal(a[~sel], b[~sel]):
                raise ValueError("Stationary or native forecasts changed")
            a, b = trial_measures(a), trial_measures(b)
            for x in (a, b):
                x["balanced_presence"] = (x["incoming"] + x["return_correct"]) / 2
            result[env][mode] = {
                k: intervals(a[k] - b[k])
                for k in ("incoming", "return_correct", "site", "balanced_presence")
            }
    return result


def run(data, w, refs, out):
    release = json.loads((w / "weights.json").read_text())
    mp = data / "manifest.json"
    rows = json.loads(mp.read_text())["rows"]
    if (
        release["pinned"] != FROZEN
        or sha(mp) != FROZEN["panel"]
        or len({r["seed"] for r in rows}) != 256
        or any(r["seed"] // 1000000 != 78 for r in rows)
    ):
        raise ValueError("Wrong screen allocation")
    for i, arm in enumerate(("plain0", "plain1")):
        g = release["gate"][arm]
        if not (
            g["repair"]
            and g["absolute"]
            and all(g["retention"].values())
            and (i == 0 or all(g["incoming"].values()))
        ):
            raise ValueError("Missing repair")
    stamp = hashlib.sha256((sha(mp) + sha(w / "weights.json")).encode()).hexdigest()
    sums = {}
    for n, arm in enumerate(("plain0", "plain1")):
        root = refs / arm
        dim = json.loads((root / "args.json").read_text())["dim"]
        if any(sha(root / k) != h for k, h in release["parents"][arm].items()):
            raise ValueError("Parent provenance")
        *models, step = load_run(str(root), "weights_100000.pt", device="cuda")
        if step != 100000:
            raise ValueError("Wrong parent step")
        models = tuple(m.eval() for m in models)
        anchor = restore(
            ContextResidual(dim), w / f"{arm}-anchor.pt", release["anchors"][arm]
        )
        heads = {
            k: restore(
                MotionForecast(dim, anchor), w / f"{arm}-{k}.pt", release[k][arm]
            )
            for k in ("located", "varied")
        }
        correction = restore(
            SpatialCorrection(dim), w / f"{arm}-aligned.pt", release["aligned"][arm]
        ).to(memory_format=torch.channels_last)
        items = []
        for idx, r in enumerate(rows):
            path = data / "scenes" / r["file"]
            if sha(path) != r["sha256"]:
                raise ValueError("Changed 78M layout")
            with np.load(path) as z:
                items.append(
                    dict(
                        seed=r["seed"],
                        **{
                            env: score(z, env, models, anchor, heads, correction)
                            for env in ("open", "hidden")
                        },
                    )
                )
            if (idx + 1) % 16 == 0:
                print("scenes_done", n * 256 + idx + 1, flush=True)
        counts = {
            env: {
                mode: np.sum([r[env]["routes"][mode] for r in items], axis=0).tolist()
                for mode in items[0][env]["routes"]
            }
            for env in ("open", "hidden")
        }
        if counts != release["expected_routes"]:
            raise ValueError("Screened query routing differs from input qualification")
        sums[arm] = {
            k: summarize(
                [{env: r[env][k] for env in ("open", "hidden")} for r in items]
            )
            for k in ("aligned", "routed")
        }
        sums[arm]["aligned_minus_routed"] = comparisons(items)
        atomic_json(out / f"{arm}.json", dict(stamp=stamp, items=items, counts=counts))
    atomic_json(
        out / "screened.json",
        dict(
            stamp=stamp,
            arms=sums,
            both_pass=all(v["aligned"]["passes"] for v in sums.values()),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("data", "weights", "refs", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    run(a.data, a.weights, a.refs, a.out)
