"""Score native ending choices with equal-length histories and a fixed forecast horizon."""

import argparse
import json
from pathlib import Path

import numpy as np

from destination_probe import digest
from jepatrain.placement_eval import intervals, scene
from jepatrain.reeval import load_run

# These are zero-based final observed frames of movies rendered at 4 fps.
CUTOFFS = (15, 16, 17, 19, 21)
ROUTES = ("return", "incoming", "shuffle")
CONTEXT = 20


def forecast_windows(masked):
    for last in CUTOFFS:
        indices = np.arange(last + 1 - CONTEXT, last + 1)
        # Reuse pre-action footage for the missing leading frames, as in the horizon control.
        indices = np.where(indices < 0, indices % 4, indices)
        movie = masked[:, indices]
        yield f"movie_{last}", movie
        yield f"still_{last}", np.repeat(movie[:, -1:], CONTEXT, axis=1)


def timing_scene(z, enc, tgt, pred):
    return scene(z, "", enc, tgt, pred, False, windows=forecast_windows)


def extract(
    data,
    out,
    manifest,
    rows,
    arm,
    device,
    resume,
    score_scene=timing_scene,
    progress_offset=None,
):
    for name in ("weights_100000.pt", "args.json"):
        if digest(data / arm / name) != manifest["models"][arm][name]:
            raise ValueError(f"{arm} {name} changed")
    enc, tgt, pred, step = load_run(str(data / arm), "weights_100000.pt", device=device)
    if step != 100000:
        raise ValueError("wrong checkpoint")
    for model in (enc, tgt, pred):
        model.eval()
    stamp = digest(data / "manifest.json")
    results = []
    for begin in range(0, len(rows), 16):
        block = rows[begin : begin + 16]
        path = out / f"{arm}-{begin:03}.json"
        if resume and path.exists():
            saved = json.loads(path.read_text())
            if saved["manifest"] != stamp or [s["seed"] for s in saved["rows"]] != [
                r["seed"] for r in block
            ]:
                raise ValueError("resume inputs changed")
        else:
            scored = []
            for r in block:
                p = data / "scenes" / r["file"]
                if digest(p) != r["sha256"]:
                    raise ValueError(f"scene changed: {p}")
                with np.load(p) as z:
                    scores = score_scene(z, enc, tgt, pred)
                scored.append({"seed": r["seed"], "distances": scores})
            saved = dict(manifest=stamp, rows=scored)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(saved, allow_nan=False))
            tmp.replace(path)
        results.extend(saved["rows"])
        print(
            "scenes_done",
            len(results)
            + (
                (len(rows) if arm == "treatment" else 0)
                if progress_offset is None
                else progress_offset
            ),
            flush=True,
        )
    return results


def credit(rows, key):
    ds = np.array([r["distances"][key] for r in rows])
    if ds.shape != (128, 3, 2) or not np.isfinite(ds).all():
        raise ValueError("invalid score array")
    m = (ds[:, :, 0] - ds[:, :, 1]) * np.array([-1, 1, -1])
    return (m > 1e-12) + 0.5 * (abs(m) <= 1e-12)


def summarize(rows, meta):
    out = {}
    for last in CUTOFFS:
        movie, still = (credit(rows, f"{k}_{last}") for k in ("movie", "still"))
        out[str(last)] = dict(
            time_s=last / 4,
            movie=intervals(movie),
            still=intervals(still),
            movie_minus_still=intervals(movie - still),
            change_from_3_75=intervals(movie - credit(rows, "movie_15")),
            by_start={
                n: intervals(movie[[r["start"] == n for r in meta]]) for n in (1, 2)
            },
            by_hopper_side={
                s: intervals(movie[[r["hopper"] == s for r in meta]])
                for s in ("left", "right")
            },
        )
    return dict(
        cutoffs=out,
        visible=intervals(credit(rows, "visible")),
        primary_pass=all(v[1] > 0.60 for v in out["16"]["movie"][:2]),
    )


def run(data, out, device, resume):
    manifest = json.loads((data / "manifest.json").read_text())
    meta = [r for r in manifest["rows"] if r["split"] == "test"]
    if len(meta) != 128 or len({r["seed"] for r in meta}) != 128:
        raise ValueError("expected 128 distinct test layouts")
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    for arm in ("control", "treatment"):
        rows = extract(data, out, manifest, meta, arm, device, resume)
        results[arm] = summarize(rows, meta)
    path = out / "timing-summary.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(
            dict(
                routes=ROUTES,
                frames=CONTEXT,
                target_slot=7,
                scenes=len(meta),
                arms=results,
            ),
            indent=1,
            allow_nan=False,
        )
    )
    tmp.replace(path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--auto-resume", action="store_true")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    run(a.data, a.out, a.device, a.auto_resume)
