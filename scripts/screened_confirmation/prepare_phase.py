"""Bind both varied-phase checkpoints only after the replicated 69M ordinary criterion passes."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from context_future_train import ContextResidual
from jepatrain.placement_eval import intervals
from mixed_motion_train import MotionForecast
from prepare_ordinary_scale import read, sha
from prepare_patch_focus import ARMS, gate, verify
from screened_confirmation.phase_protocol import (
    ORDINARY_CONDITIONS,
    PANEL_ARCHIVE,
    PANEL_MANIFEST,
    PANEL_QUALIFICATION,
    PHASE_MANIFEST,
    PHASE_PROTOCOL,
    SCREEN_PROTOCOL,
)
from site_choice_score import trial_measures


def ordinary_gate(scores, report, arm, stamp):
    if (
        scores["stamp"] != stamp
        or report["stamp"] != stamp
        or report["parent"] != arm
        or report["steps"] != 100000
    ):
        raise ValueError("Wrong 69M parent, training manifest or milestone")
    checked = {}
    for name in sorted(ORDINARY_CONDITIONS):
        phase, light = name.split("/")
        raw = scores["scenes"][phase][light]
        summary = report["by_method"]["varied"][name]
        metrics = {}
        for mode, metric_names in (
            ("movie", ("site_by_route", "incoming", "return_correct")),
            ("visible", ("site_by_route",)),
        ):
            distances = np.asarray(raw[mode])
            if distances.shape != (256, 3, 3) or not np.isfinite(distances).all():
                raise ValueError(f"Invalid 69M distance matrix at {name}/{mode}")
            measures = trial_measures(distances)
            for k in metric_names:
                val = intervals(measures[k])
                if not np.array_equal(val, summary[mode][k]):
                    raise ValueError(f"69M raw and reported {name}/{mode}/{k} disagree")
                metrics[mode, k] = val
        outcome = gate(
            metrics["visible", "site_by_route"],
            metrics["movie", "site_by_route"],
            metrics["movie", "incoming"],
            metrics["movie", "return_correct"],
        )
        flags = {k.removeprefix("ordinary_"): val for k, val in outcome.items()}
        if any(report["criteria"][name][k] is not v for k, v in flags.items()):
            raise ValueError(f"Inconsistent ordinary eligibility at {name}")
        checked[name] = all(flags.values())
    if report["ordinary_visible_pass"] is not True or not all(checked.values()):
        raise ValueError(f"{arm} failed the early/late absolute ordinary criterion")
    return checked


def bind(panel, study, refs, mixed):
    # Do not create any staging directory before both parents and all sources are verified.
    mpath = study / "payload/manifest.json"
    verify(mpath, PHASE_MANIFEST)
    verify(study / "frozen-protocol.md", PHASE_PROTOCOL)
    verify(panel / "code/docs/2026-11-28-screened-transfer.md", SCREEN_PROTOCOL)
    verify(panel / "qualification.json", PANEL_QUALIFICATION)
    verify(panel / "reserved/manifest.json", PANEL_MANIFEST)
    verify(panel / "reserved/scenes.tar", PANEL_ARCHIVE)
    qual = read(panel / "qualification.json")
    if (
        qual["manifest_sha256"] != PANEL_MANIFEST
        or qual["archive_sha256"] != PANEL_ARCHIVE
    ):
        raise ValueError("Invalid physical qualification")
    m = read(mpath)
    anchor = mixed / "payload/manifest.json"
    verify(anchor, m["mixed_manifest_sha256"])
    old = read(anchor)
    if any(old[k] != m[k] for k in ("heads", "parents")):
        raise ValueError("Mismatched reference encoder or anchor")
    confirmation = [r for r in m["rows"] if r["split"] == "confirm"]
    reserved = read(panel / "reserved/manifest.json")["rows"]
    if (
        len(confirmation) != 256
        or any(
            r["family"] != "ordinary" or r["seed"] // 1000000 != 69
            for r in confirmation
        )
        or len(set(r["seed"] for r in reserved)) != 256
        or any(r["seed"] // 1000000 != 70 for r in reserved)
        or {r["seed"] for r in reserved}.intersection(r["seed"] for r in m["rows"])
    ):
        raise ValueError("Incorrect or overlapping 69M/70M scene inventories")
    weights = dict(
        architecture="MotionForecast",
        treatment="varied",
        step=100000,
        training_protocol=PHASE_PROTOCOL,
        phase_manifest=PHASE_MANIFEST,
        screened_protocol=SCREEN_PROTOCOL,
        reserved_manifest=PANEL_MANIFEST,
        parents=m["parents"],
        heads={},
        varied_heads={},
        ordinary_passes={},
        ordinary_conditions={},
    )
    files = {}
    for i, arm in enumerate(ARMS):
        root = study / f"s{i}"
        paths = dict(
            head=root / "results/head-varied-100000.pt",
            scores=root / "results/varied-100000.json",
            analysis=root / "analysis-100000.json",
            complete=root / "results/complete.json",
            manifest=mpath,
        )
        cert = read(root / "varied-100000-provenance.json")
        if cert != dict(
            parent=arm,
            step=100000,
            treatment="varied",
            sha256={k: sha(p) for k, p in paths.items()},
        ):
            raise ValueError("Wrong varied-phase checkpoint or score certificate")
        stamp = hashlib.sha256((PHASE_MANIFEST + arm).encode()).hexdigest()
        if read(paths["complete"]) != dict(parent=arm, steps=100000, stamp=stamp):
            raise ValueError("Incomplete 100k phase-coverage trial")
        conds = ordinary_gate(
            read(paths["scores"]), read(paths["analysis"]), arm, stamp
        )
        if set(m["parents"][arm]) != {"weights_100000.pt", "args.json"}:
            raise ValueError("Incomplete parent identity")
        for filename, h in m["parents"][arm].items():
            verify(refs / arm / filename, h)
        dim = read(refs / arm / "args.json")["dim"]
        original = ContextResidual(dim)
        base = mixed / f"payload/{arm}-head.pt"
        prev = m["heads"][arm]
        verify(base, prev["sha256"])
        for module, file, identity in (
            (original, base, prev["stamp"]),
            (MotionForecast(dim, original), paths["head"], stamp),
        ):
            model = torch.load(file, map_location="cpu", weights_only=True)
            if model["step"] != 100000 or model["stamp"] != identity:
                raise ValueError("Wrong inherited or varied checkpoint")
            module.load_state_dict(model["head"], strict=True)
            if any(not p.isfinite().all() for p in module.parameters()):
                raise ValueError("Nonfinite checkpoint weights")
        files[f"{arm}-head.pt"] = base
        files[f"{arm}-varied.pt"] = paths["head"]
        weights["ordinary_conditions"][arm] = conds
        weights["ordinary_passes"][arm] = True
        weights["heads"][arm] = dict(
            sha256=prev["sha256"], training_manifest=prev["stamp"]
        )
        weights["varied_heads"][arm] = dict(
            sha256=cert["sha256"]["head"],
            training_manifest=stamp,
            parent=arm,
            provenance=cert["sha256"],
        )
    target = panel / "qualified-phase"
    if target.exists():
        if read(target / "weights.json") != weights or any(
            sha(target / k) != sha(p) for k, p in files.items()
        ):
            raise ValueError("Conflicting prior phase binding")
    else:
        with TemporaryDirectory(dir=panel) as temp:
            stage = Path(temp) / "binding"
            stage.mkdir()
            for k, p in files.items():
                shutil.copyfile(p, stage / k)
            (stage / "weights.json").write_text(json.dumps(weights, indent=2))
            stage.rename(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("panel", "study", "refs", "mixed"):
        parser.add_argument(name, type=Path)
    a = parser.parse_args()
    bind(a.panel, a.study, a.refs, a.mixed)
    print("Both varied 100k heads passed all four 69M phase/lighting conditions.")
