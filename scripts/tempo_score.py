"""Frozen forecasts when physical phase and the time on the video clock come apart."""

import argparse
import json
from pathlib import Path

import numpy as np
from destination_timing import CONTEXT, ROUTES, extract
from jepatrain.placement_eval import intervals, scene

SPEEDS = ("original", "slower")
CUTOFFS = (64, 76, 91)  # units of 1/16 second


def indices(ticks, cutoff):
    observation = cutoff - np.arange(CONTEXT - 1, -1, -1) * 4
    # Same pre-action padding as the original fixed-horizon study.
    observation = np.where(observation < 0, observation % 16, observation)
    ix = np.searchsorted(ticks, observation)
    if not np.array_equal(ticks[ix], observation):
        raise ValueError("missing physical frame")
    return ix


def tempo_scene(z, enc, tgt, pred):
    ticks = z["ticks"]

    def windows(masked):
        for cutoff in CUTOFFS:
            movie = masked[:, indices(ticks, cutoff)]
            yield f"movie_{cutoff}", movie
            yield f"still_{cutoff}", np.repeat(movie[:, -1:], CONTEXT, axis=1)

    return scene(z, "", enc, tgt, pred, False, windows=windows)


def credit(rows, key):
    ds = np.array([r["distances"][key] for r in rows])
    if ds.shape != (128, 6, 2) or not np.isfinite(ds).all():
        raise ValueError("invalid distances")
    d = (ds[:, :, 0] - ds[:, :, 1]).reshape(128, 2, 3)
    signed = d * np.array([-1, 1, -1])
    return (signed > 1e-12) + 0.5 * (abs(signed) <= 1e-12)


def summarize(rows, meta):
    full = {k: credit(rows, "movie_" + str(k)) for k in CUTOFFS}
    frames = {k: credit(rows, "still_" + str(k)) for k in CUTOFFS}
    conditions = {}
    for i, speed in enumerate(SPEEDS):
        conditions[speed] = {}
        for k in CUTOFFS:
            h = full[k][:, i]
            conditions[speed][k] = dict(
                movie=intervals(h),
                still=intervals(frames[k][:, i]),
                history_gain=intervals(h - frames[k][:, i]),
                by_start={
                    n: intervals(h[[r["start"] == n for r in meta]]) for n in (1, 2)
                },
                by_hopper={
                    s: intervals(h[[r["hopper"] == s for r in meta]])
                    for s in ("left", "right")
                },
            )
    orig_a, orig_d = full[64][:, 0], full[76][:, 0]
    slow_a, slow_d = full[76][:, 1], full[91][:, 1]
    diffs = dict(
        original_descent_minus_approach=orig_d - orig_a,
        slower_descent_minus_approach=slow_d - slow_a,
        original_minus_slower_at_4_75=orig_d - slow_a,
        slower_minus_original_at_approach=slow_a - orig_a,
        slower_minus_original_at_descent=slow_d - orig_d,
    )
    lower = [
        conditions[speed][k]["movie"][route][1]
        for speed, k in [("original", 64), ("slower", 76)]
        for route in (0, 1)
    ]
    visible = intervals(credit(rows, "visible"))
    qualified = min(route[1] for speed in visible for route in speed) > 0.75
    return dict(
        conditions=conditions,
        paired={k: intervals(v) for k, v in diffs.items()},
        visible=visible,
        visible_qualified=qualified,
        advance=qualified and min(lower) > 0.60,
    )


def main(data, out, device, resume):
    manifest = json.loads((data / "manifest.json").read_text())
    meta = manifest["rows"]
    if (
        len(meta) != 128
        or len({r["seed"] for r in meta}) != 128
        or any(r["split"] != "test" for r in meta)
    ):
        raise ValueError("expected fresh test scenes")
    for n in (1, 2):
        for side in ("left", "right"):
            if sum(r["start"] == n and r["hopper"] == side for r in meta) != 32:
                raise ValueError("unbalanced test scenes")
    out.mkdir(exist_ok=True, parents=True)
    arms = {}
    for arm in ("control", "treatment"):
        rows = extract(
            data, out, manifest, meta, arm, device, resume, score_scene=tempo_scene
        )
        arms[arm] = summarize(rows, meta)
    tmp = out / "tempo-summary.tmp"
    tmp.write_text(
        json.dumps(
            dict(
                arms=arms,
                speeds=SPEEDS,
                routes=ROUTES,
                times={k: k / 16 for k in CUTOFFS},
                layouts=128,
            ),
            indent=1,
            allow_nan=False,
        )
    )
    tmp.replace(out / "tempo-summary.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--auto-resume", action="store_true")
    a = ap.parse_args()
    main(a.data, a.out, a.device, a.auto_resume)
