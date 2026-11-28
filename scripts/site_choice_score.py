"""Independent same-count site choices and conditional presence judgments from frozen checkpoints."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from destination_timing import extract
from jepatrain.placement_eval import intervals, scene

CUTS = (15, 16, 19, 23)
MODELS = ("control", "treatment", "plain0", "plain1", "id0", "id1", "motion0")


def windows(q, box=None):
    yield "preaction", q[:, np.arange(20) % 4]
    for last in CUTS:
        ix = np.arange(last - 19, last + 1)
        x = q[:, np.where(ix < 0, ix % 4, ix)]
        yield f"movie_{last}", x
        yield f"still_{last}", np.repeat(x[:, -1:], 20, axis=1)
        if box is not None and last == 16:
            # Keep each airborne path, exchange the lower image between the two incoming routes.
            split = max(0, int(np.nonzero(box)[0].min()) * 8 - 8)
            hybrid = x.copy()
            hybrid[1:, :, split:] = x[[2, 1], :, split:]
            yield "upper_original_lower_exchanged_16", hybrid


def score_scene(z, enc, tgt, pred):
    subset = np.flatnonzero(z["union"][z["box"]])

    def compare(x, bank):
        d = (x[:, None] - bank[None]).abs().mean(-1)
        sel = torch.as_tensor(subset, device=x.device)
        views = (d.mean(-1), d.index_select(-1, sel).mean(-1))
        return (
            torch.stack([v.reshape(len(x), 3, 4).mean(-1) for v in views])
            .cpu()
            .tolist()
        )

    return scene(
        z, "", enc, tgt, pred, False, windows=lambda q: windows(q, z["box"]), compare_candidates=compare
    )


def wins(m):
    return (m > 1e-12) + 0.5 * (np.abs(m) <= 1e-12)


def trial_measures(d):
    # axes are layout, movie (return/A/B), candidate (unchanged/A/B).
    b_preference = d[:, 1:, 1] - d[:, 1:, 2]
    site = wins(b_preference * [-1, 1])
    incoming = wins(
        np.stack([d[:, 1, 0] - d[:, 1, 1], d[:, 2, 0] - d[:, 2, 2]], axis=1)
    )
    ret = wins(d[:, 0, 1:] - d[:, 0, 0, None]).mean(1)
    return dict(
        site=site.mean(1),
        site_by_route=site,
        both_correct=(site == 1).all(1),
        ordering=wins(b_preference[:, 1] - b_preference[:, 0]),
        incoming=incoming.mean(1),
        return_correct=ret,
    )


def summarize(rows, meta):
    metrics = {}
    for name in rows[0]["distances"]:
        d = np.array([r["distances"][name] for r in rows])
        if d.shape != (128, 2, 3, 3) or not np.isfinite(d).all():
            raise ValueError("invalid distances")
        metrics[name] = {
            v: trial_measures(d[:, i]) for i, v in enumerate(("box", "sites"))
        }
    summary = {
        k: {v: {m: intervals(a) for m, a in ms.items()} for v, ms in views.items()}
        for k, views in metrics.items()
    }
    contrasts = {}
    for view in ("box", "sites"):
        for name in ("site", "incoming"):
            for cut in CUTS:
                movie = metrics[f"movie_{cut}"][view][name]
                contrasts[f"{view}_{name}_movie_minus_still_{cut}"] = intervals(
                    movie - metrics[f"still_{cut}"][view][name]
                )
    for name in ("site", "incoming"):
        contrasts[f"{name}_local_minus_box_approach"] = intervals(
            metrics["movie_16"]["sites"][name] - metrics["movie_16"]["box"][name]
        )
    hybrid = "upper_original_lower_exchanged_16"
    if hybrid in metrics:
        for view in ("box", "sites"):
            contrasts[f"{view}_intact_minus_exchanged_floor_site"] = intervals(
                metrics["movie_16"][view]["site"] - metrics[hybrid][view]["site"]
            )
    by_group = {}
    for field in ("start", "hopper"):
        by_group[field] = {
            str(value): intervals(
                metrics["movie_16"]["box"]["site"][[r[field] == value for r in meta]]
            )
            for value in sorted({r[field] for r in meta})
        }
    lower = lambda key: min(x[1] for x in summary[key]["box"]["site_by_route"])
    return dict(
        stages=summary,
        paired=contrasts,
        by_group=by_group,
        visible_qualified=lower("visible") > 0.75,
        early_site_pass=lower("visible") > 0.75 and lower("movie_16") > 0.60,
    )


def main(data, out, device, resume):
    manifest = json.loads((data / "manifest.json").read_text())
    meta = manifest["rows"]
    if len(meta) != 128 or len({r["seed"] for r in meta}) != 128:
        raise ValueError("scene count")
    arms = {}
    for i, arm in enumerate(MODELS):
        rows = extract(
            data,
            out,
            manifest,
            meta,
            arm,
            device,
            resume,
            score_scene=score_scene,
            progress_offset=i * len(meta),
        )
        arms[arm] = summarize(rows, meta)
        p = out / f"{arm}-summary.json"
        p.write_text(json.dumps(arms[arm], allow_nan=False))
    p = out / "site-summary.tmp"
    p.write_text(json.dumps(dict(layouts=128, arms=arms), indent=1, allow_nan=False))
    p.replace(out / "site-summary.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--auto-resume", action="store_true")
    a = ap.parse_args()
    main(a.data, a.out, a.device, a.auto_resume)
