"""Bind the correctly located 100k adapters only after ordinary-first panel allocation."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil

import numpy as np
import torch

from context_future_train import ContextResidual
from jepatrain.placement_eval import intervals
from mixed_motion_train import MotionForecast
from prepare_ordinary_scale import ARCHIVE_STAMP, RESERVED_STAMP, read, sha
from site_choice_score import trial_measures


from screened_confirmation.patch_protocol import (
    FOCUS,
    FOCUS_PROTOCOL,
    SCALE,
    SCALE_PROTOCOL,
    SCREEN_PROTOCOL,
)


ARMS = ("plain0", "plain1")
LIGHTS = ("lit", "unshadowed")


def verify(path, digest):
    if sha(path) != digest:
        raise ValueError(f"Frozen identity mismatch in {path}")


def gate(revealed, early, incoming, returned):
    r = np.array(revealed)
    s = np.array(early)
    if r.shape != (2, 3) or s.shape != (2, 3):
        raise ValueError("Expected both route-specific site intervals")
    values = np.vstack([r, s, incoming, returned])
    if (
        values.shape != (6, 3)
        or not np.isfinite(values).all()
        or not (
            (values >= 0).all()
            and (values <= 1).all()
            and (values[:, 1] <= values[:, 2]).all()
        )
    ):
        raise ValueError("Invalid ordinary confidence intervals")
    return dict(
        ordinary_revealed=bool(min(r[:, 1]) > 0.75),
        ordinary_site=bool(min(s[:, 1]) > 0.60),
        ordinary_incoming=bool(values[4, 1] > 0.60),
        ordinary_return=bool(values[5, 1] > 0.60),
    )


def ordinary_priority(scale):
    verify(scale / "frozen-protocol.md", SCALE_PROTOCOL)
    evidence = {}
    for i, arm in enumerate(ARMS):
        root = scale / f"s{i}"
        manifest = scale / "payload" / arm / "manifest.json"
        verify(manifest, SCALE[arm])
        report = read(root / "conclusion.json")
        if (
            report["parent"] != arm
            or report["stamp"] != SCALE[arm]
            or read(root / "results/complete.json")
            != dict(parent=arm, steps=100000, stamp=SCALE[arm])
        ):
            raise ValueError("Ordinary-scale result parent, data or step mismatch")
        lights = {}
        for light in LIGHTS:
            vals = report["conditions"][f"100000/{light}"]
            verify(
                root / "results/head-expanded-100000.pt", vals["expanded_head_sha256"]
            )
            decision = gate(
                vals["revealed_site_by_route"],
                vals["site_by_route"],
                vals["incoming"],
                vals["correct_return"],
            )
            passed = all(decision.values())
            if vals["eligibility"] is not passed:
                raise ValueError("Inconsistent ordinary-scale decision")
            lights[light] = passed
        passed = all(lights.values())
        if report["criteria"]["eligibility"] is not passed:
            raise ValueError("Inconsistent ordinary-scale aggregate")
        evidence[arm] = dict(
            passed=passed,
            lights=lights,
            conclusion_sha256=sha(root / "conclusion.json"),
        )
    if all(row["passed"] for row in evidence.values()):
        raise ValueError("The two 8,192-layout heads qualify and have first priority")
    return evidence


def unused(panel):
    for name in ("hidden-one-mixed", "hidden-one-ordinary8192"):
        state = panel.parent / f"cloud/state/{name}.json"
        if state.exists():
            history = read(state)
            if history.get("renting") or history["episodes"]:
                raise ValueError(f"Prior or active screened rental for {name}")
    for path in (panel / "results", panel / "ordinary8192-results"):
        if path.exists() and any(path.glob("*.json")):
            raise ValueError(f"Reserved screened panel has existing results in {path}")


def patch_gate(raw, report, arm, stamp):
    if raw["stamp"] != stamp or report["parent"] != arm or report["steps"] != 100000:
        raise ValueError("Incorrect located score parent, data stamp or milestone")
    lights = {}
    for light in LIGHTS:
        scored = raw["scenes"]["ordinary"][light]
        checked = {}
        for mode, keys in (
            ("visible", ("site_by_route",)),
            ("movie", ("site_by_route", "incoming", "return_correct")),
        ):
            distances = np.array(scored[mode])
            if distances.shape != (256, 3, 3) or not np.isfinite(distances).all():
                raise ValueError("Invalid ordinary score matrix")
            measures = trial_measures(distances)
            for k in keys:
                value = intervals(measures[k])
                previous = report["by_method"]["located"][f"ordinary/{light}"][mode][k]
                if not np.array_equal(value, previous):
                    raise ValueError(
                        "Located final report and raw scene scores disagree"
                    )
                checked[mode, k] = value
        decision = gate(
            checked["visible", "site_by_route"],
            checked["movie", "site_by_route"],
            checked["movie", "incoming"],
            checked["movie", "return_correct"],
        )
        if any(report["criteria"][light][k] is not v for k, v in decision.items()):
            raise ValueError(
                "Located ordinary endpoint flags disagree with the raw scores"
            )
        lights[light] = all(decision.values())
    if report["ordinary_visible_pass"] is not True or not all(lights.values()):
        raise ValueError(f"{arm} failed ordinary absolute eligibility")
    return lights


def bind(study, scale, panel, mixed, refs, target):
    unused(panel)
    priority = ordinary_priority(scale)
    manifest = study / "payload/manifest.json"
    verify(manifest, FOCUS)
    verify(study / "frozen-protocol.md", FOCUS_PROTOCOL)
    verify(panel / "code/docs/2026-11-28-screened-transfer.md", SCREEN_PROTOCOL)
    m = read(manifest)
    verify(mixed / "payload/manifest.json", m["mixed_manifest_sha256"])
    verify(study / "payload/weights.npz", m["weights_sha256"])
    verify(study / "qualification.json", m["qualification_sha256"])
    result = dict(
        architecture="MotionForecast",
        treatment="located",
        step=100000,
        training_protocol=FOCUS_PROTOCOL,
        screened_protocol=SCREEN_PROTOCOL,
        focus_manifest=FOCUS,
        ordinary8192=priority,
        reserved_manifest=RESERVED_STAMP,
        parents=m["parents"],
        heads={},
        located_heads={},
        ordinary_passes={},
    )
    sources = {}
    for i, arm in enumerate(ARMS):
        root = study / f"s{i}"
        paths = dict(
            head=root / "results/head-located-100000.pt",
            scores=root / "results/located-100000.json",
            analysis=root / "analysis-100000.json",
            complete=root / "results/complete.json",
            manifest=manifest,
        )
        cert = read(root / "located-100000-provenance.json")
        if cert != dict(
            parent=arm,
            step=100000,
            treatment="located",
            sha256={k: sha(p) for k, p in paths.items()},
        ):
            raise ValueError("Incorrect located model or score provenance")
        stamp = hashlib.sha256((FOCUS + arm).encode()).hexdigest()
        if read(paths["complete"]) != dict(parent=arm, steps=100000, stamp=stamp):
            raise ValueError("Incomplete located parent")
        patch_gate(read(paths["scores"]), read(paths["analysis"]), arm, stamp)
        root_ref = refs / arm
        if set(m["parents"][arm]) != {"args.json", "weights_100000.pt"}:
            raise ValueError("Incomplete parent identity")
        for k, v in m["parents"][arm].items():
            verify(root_ref / k, v)
        dim = read(root_ref / "args.json")["dim"]
        base = ContextResidual(dim)
        baseline = mixed / f"payload/{arm}-head.pt"
        meta = m["heads"][arm]
        verify(baseline, meta["sha256"])
        for module, source, ident in (
            (base, baseline, meta["stamp"]),
            (MotionForecast(dim, base), paths["head"], stamp),
        ):
            saved = torch.load(source, map_location="cpu", weights_only=True)
            if saved["step"] != 100000 or saved["stamp"] != ident:
                raise ValueError("Wrong head identity or step")
            module.load_state_dict(saved["head"], strict=True)
            if any(not t.isfinite().all() for t in module.parameters()):
                raise ValueError("Nonfinite weights")
        result["heads"][arm] = dict(
            sha256=meta["sha256"], training_manifest=meta["stamp"]
        )
        result["located_heads"][arm] = dict(
            sha256=cert["sha256"]["head"],
            training_manifest=stamp,
            parent=arm,
            provenance=cert["sha256"],
        )
        result["ordinary_passes"][arm] = True
        sources[f"{arm}-head.pt"] = baseline
        sources[f"{arm}-located.pt"] = paths["head"]
    verify(panel / "reserved/manifest.json", RESERVED_STAMP)
    qual = read(panel / "qualification.json")
    if (
        qual["layouts"] != 256
        or qual["manifest_sha256"] != RESERVED_STAMP
        or qual["archive_sha256"] != ARCHIVE_STAMP
    ):
        raise ValueError("Wrong screened panel qualification")
    reserved = {r["seed"] for r in read(panel / "reserved/manifest.json")["rows"]}
    if len(reserved) != 256 or reserved.intersection(r["seed"] for r in m["rows"]):
        raise ValueError("Ineligible panel overlap")
    verify(panel / "reserved/scenes.tar", ARCHIVE_STAMP)
    if target.exists():
        if read(target / "weights.json") != result or any(
            sha(target / k) != sha(p) for k, p in sources.items()
        ):
            raise ValueError("Conflicting existing patch binding")
        return
    with TemporaryDirectory(dir=target.parent) as temp:
        stage = Path(temp) / "binding"
        stage.mkdir()
        for filename, source in sources.items():
            shutil.copyfile(source, stage / filename)
        (stage / "weights.json").write_text(json.dumps(result, indent=2))
        stage.rename(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("study", "scale", "panel", "mixed", "refs", "target"):
        parser.add_argument(field, type=Path)
    a = parser.parse_args()
    bind(a.study, a.scale, a.panel, a.mixed, a.refs, a.target)
    print("Verified both located 100k heads and ordinary-scale first priority.")
