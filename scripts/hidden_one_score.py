"""Apply the frozen visible-trained adapters to a physically screened one-transfer test."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from context_future_train import ContextResidual, pack
from jepatrain.placement_eval import scene, intervals
from jepatrain.reeval import load_run
from site_choice_score import trial_measures


def windows(q, hidden):
    ix = np.arange(-3, 17)
    early = q[:, np.where(ix < 0, ix % 4, ix)]
    yield "pre", q[:, np.arange(20) % 4]
    yield "early", early
    yield "still_early", np.repeat(early[:, -1:], 20, axis=1)
    late = q[:, 7:27]
    yield "late", late
    yield "still_late", np.repeat(late[:, -1:], 20, axis=1)
    if hidden:
        truncated = late.copy()
        # Slots 0..9 are footage at 1.75..4.00 s. The following ten are a common opaque view.
        truncated[:, 10:] = q[0, 26]
        yield "carry_then_covered", truncated


@torch.inference_mode()
def score_scene(z, light, models, head, original=None, varied=None, rest_heads=None):
    hidden = light == "hidden"
    keys = ["visible", "pre", "early", "still_early", "late", "still_late"] + (
        ["carry_then_covered"] if hidden else []
    )
    it = iter(keys)
    reps = {}

    def collect(x, bank):
        reps[next(it)] = x
        reps["bank"] = bank
        return []

    routes = {}

    def observed_windows(q):
        for key, frames in windows(q, hidden):
            if varied is not None or rest_heads is not None:
                from screened_confirmation.routing import moving

                routes[key] = moving(frames, z[light + "_hopper"])
            yield key, frames

    scene(
        z,
        light + "_",
        *models,
        False,
        windows=observed_windows,
        compare_candidates=collect,
    )

    def dist(x):
        error = (x[:, None] - reps["bank"][None]).abs()
        d = error.mean((-1, -2)) if original is None else error.mean(-1).mean(-1)
        return d.reshape(len(x), 3, 4).mean(-1).cpu().tolist()

    out = {"visible": dist(reps["visible"])}
    previous_precision = torch.get_float32_matmul_precision()
    if reps["visible"].is_cuda:
        torch.set_float32_matmul_precision("high")
    try:
        if varied is None and rest_heads is None:
            return score_windows(keys, reps, head, original, out, dist)
        visible = out["visible"]
        record = score_windows(
            keys, reps, head, original, {}, dist, varied, routes, rest_heads
        )
        return dict(
            routes={k: v.tolist() for k, v in routes.items()},
            **{
                method: {
                    "visible": visible,
                    **{k: vals[method] for k, vals in record.items()},
                }
                for method in (
                    rest_heads
                    if rest_heads is not None
                    else ("located", "varied", "routed")
                )
            },
        )
    finally:
        torch.set_float32_matmul_precision(previous_precision)


def score_windows(
    keys, reps, head, original, out, dist, varied=None, routes=None, rest_heads=None
):
    for k in keys[1:]:
        ref = (
            reps["pre"]
            if k == "pre"
            else (
                reps["still_early"]
                if k in ("early", "still_early")
                else reps["still_late"]
            )
        )
        if original is None:
            forecast = head(pack(reps[k], ref, reps["pre"], True))
        else:
            # Reuse the exact local/global feature construction from mixed-motion training.
            from mixed_motion_train import inputs

            mode = (
                "pre"
                if k == "pre"
                else ("still" if k.startswith("still_") else "movie")
            )
            current = {mode: reps[k], "still": ref, "pre": reps["pre"]}
            x, g = inputs(current, original, mode)
            device = reps[k].device
            x, g = x.to(device), g.to(device)
            forecast = head(x, g)
            if rest_heads is not None:
                choose = torch.as_tensor(routes[k], device=device)[:, None, None]
                out[k] = {
                    name: dist(torch.where(choose, forecast, model(x, g)))
                    for name, model in rest_heads.items()
                }
                continue
            if varied is not None:
                rest = varied(x, g)
                selected = torch.where(
                    torch.as_tensor(routes[k], device=device)[:, None, None],
                    forecast,
                    rest,
                )
                out[k] = {
                    "located": dist(forecast),
                    "varied": dist(rest),
                    "routed": dist(selected),
                }
                continue
        out[k] = dist(forecast)
    return out


def summarize(rows):
    summary = {}
    raw = {}
    for l in ("hidden", "open"):
        m = {}
        for k in rows[0][l]:
            d = np.array([r[l][k] for r in rows])
            if d.shape != (256, 3, 3) or not np.isfinite(d).all():
                raise ValueError("incomplete or invalid scores")
            v = trial_measures(d)
            v["balanced_presence"] = (v["incoming"] + v["return_correct"]) / 2
            m[k] = v
        raw[l] = m
        summary[l] = {
            k: {metric: intervals(values) for metric, values in scores.items()}
            for k, scores in m.items()
        }
    h = raw["hidden"]
    if not np.allclose(h["still_late"]["site"], 0.5) or not np.allclose(
        h["still_late"]["balanced_presence"], 0.5
    ):
        raise ValueError("route information in late static control")
    out = {
        k: intervals(h["late"][k] - h["still_late"][k])
        for k in ("incoming", "return_correct", "site", "balanced_presence")
    }
    summary["hidden_movie_minus_static"] = out
    summary["hidden_minus_open_late"] = {
        k: intervals(h["late"][k] - raw["open"]["late"][k]) for k in out
    }
    summary["full_minus_carry_only"] = {
        k: intervals(h["late"][k] - h["carry_then_covered"][k]) for k in out
    }
    by = summary["hidden"]
    summary["passes"] = (
        min(v[1] for v in by["visible"]["site_by_route"]) > 0.75
        and min(by["late"][k][1] for k in ("incoming", "return_correct")) > 0.60
        and out["balanced_presence"][1] >= 0.10
    )
    return summary


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main(
    data,
    refs,
    out,
    mixed=None,
    ordinary_scale=None,
    patch_focus=None,
    phase_coverage=None,
):
    meta = json.loads((data / "manifest.json").read_text())
    rows = meta["rows"]
    if len(rows) != 256 or len({v["seed"] for v in rows}) != 256:
        raise ValueError("invalid duplicate or missing layouts")
    stamp = sha(data / "manifest.json")
    binding = mixed or ordinary_scale or patch_focus or phase_coverage
    weights = data if binding is None else binding
    specs = (
        meta if binding is None else json.loads((weights / "weights.json").read_text())
    )
    if binding is not None:
        if (
            specs["ordinary_passes"] != {"plain0": True, "plain1": True}
            or specs["reserved_manifest"] != stamp
        ):
            raise ValueError(
                "ordinary visible gate or reserved scene provenance mismatch"
            )
        if ordinary_scale is not None and (
            specs["architecture"] != "ContextResidual"
            or specs["training_layouts"] != 8192
            or specs["step"] != 100000
        ):
            raise ValueError("wrong ordinary scaling model")
        if patch_focus is not None:
            from screened_confirmation.patch_protocol import (
                FOCUS,
                FOCUS_PROTOCOL,
                SCREEN_PROTOCOL,
            )

            if (
                specs["architecture"] != "MotionForecast"
                or specs["treatment"] != "located"
                or specs["step"] != 100000
                or specs["training_protocol"] != FOCUS_PROTOCOL
                or specs["screened_protocol"] != SCREEN_PROTOCOL
                or specs["focus_manifest"] != FOCUS
                or set(specs["ordinary8192"]) != {"plain0", "plain1"}
                or not any(
                    entry["passed"] is False for entry in specs["ordinary8192"].values()
                )
            ):
                raise ValueError(
                    "Incorrect patch protocol, treatment, or panel allocation"
                )
        if phase_coverage is not None:
            from screened_confirmation.phase_protocol import (
                ORDINARY_CONDITIONS,
                PANEL_MANIFEST,
                PHASE_MANIFEST,
                PHASE_PROTOCOL,
                SCREEN_PROTOCOL,
            )

            expected = {name: True for name in ORDINARY_CONDITIONS}
            if (
                specs["architecture"] != "MotionForecast"
                or specs["treatment"] != "varied"
                or specs["step"] != 100000
                or stamp != PANEL_MANIFEST
                or specs["phase_manifest"] != PHASE_MANIFEST
                or specs["training_protocol"] != PHASE_PROTOCOL
                or specs["screened_protocol"] != SCREEN_PROTOCOL
                or specs["ordinary_conditions"]
                != {arm: expected for arm in ("plain0", "plain1")}
            ):
                raise ValueError(
                    "Incorrect 70M panel or incomplete varied-phase qualification"
                )
        stamp = hashlib.sha256(
            (stamp + sha(weights / "weights.json")).encode()
        ).hexdigest()
    summaries = {}
    for i, arm in enumerate(("plain0", "plain1")):
        root = refs / arm
        for k, v in specs["parents"][arm].items():
            if sha(root / k) != v:
                raise ValueError("parent hash")
        hp = weights / f"{arm}-head.pt"
        if sha(hp) != specs["heads"][arm]["sha256"]:
            raise ValueError("adapter hash")
        saved = torch.load(hp, map_location="cuda")
        if (
            saved["step"] != 100000
            or saved["stamp"] != specs["heads"][arm]["training_manifest"]
        ):
            raise ValueError("wrong adapter")
        enc, tgt, pred, step = load_run(str(root), "weights_100000.pt", device="cuda")
        if step != 100000:
            raise ValueError("wrong parent")
        models = tuple(m.eval() for m in (enc, tgt, pred))
        head = (
            ContextResidual(json.loads((root / "args.json").read_text())["dim"])
            .cuda()
            .eval()
        )
        head.load_state_dict(saved["head"])
        original = None
        if mixed is not None or patch_focus is not None or phase_coverage is not None:
            from mixed_motion_train import MotionForecast

            original = head
            if mixed is not None:
                hp = weights / f"{arm}-intact.pt"
                spec = specs["mixed_heads"][arm]
            else:
                treatment, manifest = (
                    ("located", specs["focus_manifest"])
                    if patch_focus is not None
                    else ("varied", specs["phase_manifest"])
                )
                hp = weights / f"{arm}-{treatment}.pt"
                spec = specs[treatment + "_heads"][arm]
                expected = hashlib.sha256((manifest + arm).encode()).hexdigest()
                if (
                    spec["parent"] != arm
                    or spec["training_manifest"] != expected
                    or spec["provenance"]["head"] != spec["sha256"]
                    or spec["provenance"]["manifest"] != manifest
                ):
                    raise ValueError(
                        "Incorrect treatment parent, protocol stamp or checkpoint"
                    )
            if sha(hp) != spec["sha256"]:
                raise ValueError("trained mixed adapter hash")
            trained = torch.load(hp, map_location="cuda")
            if (
                trained["step"] != 100000
                or trained["stamp"] != spec["training_manifest"]
            ):
                raise ValueError("trained mixed adapter identity")
            head = MotionForecast(original.dim, original).cuda().eval()
            head.load_state_dict(trained["head"])
        result = []
        for begin in range(0, len(rows), 16):
            p = out / f"{arm}-{begin:03}.json"
            batch = rows[begin : begin + 16]
            if p.exists():
                record = json.loads(p.read_text())
                if record["stamp"] != stamp or [x["seed"] for x in record["rows"]] != [
                    x["seed"] for x in batch
                ]:
                    raise ValueError("resume mismatch")
            else:
                scored = []
                for row in batch:
                    src = data / "scenes" / row["file"]
                    if sha(src) != row["sha256"]:
                        raise ValueError("scene hash")
                    with np.load(src) as z:
                        scored.append(
                            dict(
                                seed=row["seed"],
                                **{
                                    l: score_scene(z, l, models, head, original)
                                    for l in ("open", "hidden")
                                },
                            )
                        )
                record = dict(stamp=stamp, rows=scored)
                tmp = p.with_suffix(".tmp")
                tmp.write_text(json.dumps(record, allow_nan=False))
                tmp.replace(p)
            result += record["rows"]
            print("scenes_done", i * len(rows) + len(result), flush=True)
        summaries[arm] = summarize(result)
    p = out / "screened.tmp"
    p.write_text(
        json.dumps(dict(layouts=256, arms=summaries), allow_nan=False, indent=1)
    )
    p.replace(out / "screened.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "reference", "out"):
        p.add_argument(k, type=Path)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--mixed", type=Path, help="Qualified mixed adapter directory")
    group.add_argument(
        "--ordinary-scale",
        type=Path,
        help="Qualified 8192-layout ContextResidual directory",
    )
    group.add_argument(
        "--patch-focus",
        type=Path,
        help="Qualified correctly located 100k MotionForecast heads",
    )
    group.add_argument(
        "--phase-coverage",
        type=Path,
        help="Qualified varied-phase 100k MotionForecast heads",
    )
    a = p.parse_args()
    main(
        a.data,
        a.reference,
        a.out,
        a.mixed,
        a.ordinary_scale,
        a.patch_focus,
        a.phase_coverage,
    )
