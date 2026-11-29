"""Bind the 71M open-gated fixed system to its independent 72M screened confirmation."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np

from jepatrain.placement_eval import intervals
from prepare_ordinary_scale import read, sha
from prepare_patch_focus import ARMS, gate, verify
from screened_confirmation.patch_protocol import FOCUS, SCREEN_PROTOCOL
from screened_confirmation.phase_protocol import PHASE_MANIFEST
from screened_routing_score import CONDITIONS
from site_choice_score import trial_measures


def check_gate(raw, report, arm, stamp):
    if (
        raw["stamp"] != stamp
        or raw["parent"] != arm
        or report["steps"] != 100000
        or report["parent"] != arm
        or report["stamp"] != stamp
    ):
        raise ValueError("71M parent or score-manifest identity mismatch")
    by_light = {}
    for name in sorted(CONDITIONS):
        phase, light = name.split("/")
        chosen = raw["scenes"]["routed"][phase][light]
        report_cond = report["by_method"]["routed"][name]
        retained = {}
        for mode, keys in (
            ("visible", ("site_by_route",)),
            ("movie", ("site_by_route", "incoming", "return_correct")),
        ):
            ds = np.asarray(chosen[mode])
            if ds.shape != (256, 3, 3) or not np.isfinite(ds).all():
                raise ValueError("Invalid ordinary 71M scene scores")
            fixed = [
                np.asarray(raw["scenes"][model][phase][light][mode])
                for model in ("located", "varied")
            ]
            if mode == "movie":
                use = np.asarray(raw["routes"][phase][light][mode])
                if use.dtype != np.bool_ or use.shape != (256, 3):
                    raise ValueError("Missing per-history 71M route decision")
                expected = np.where(use[:, :, None], *fixed)
            else:
                expected = fixed[0]
                if not np.array_equal(expected, fixed[1]):
                    raise ValueError("Different revealed reference")
            if not np.array_equal(ds, expected):
                raise ValueError(
                    "71M recorded decision and fixed-head outputs disagree"
                )
            measured = trial_measures(ds)
            for key in keys:
                cert = intervals(measured[key])
                if not np.array_equal(cert, report_cond[mode][key]):
                    raise ValueError(
                        "71M ordinary reported and raw confidence intervals disagree"
                    )
                retained[mode, key] = cert
        condition = gate(
            retained["visible", "site_by_route"],
            retained["movie", "site_by_route"],
            retained["movie", "incoming"],
            retained["movie", "return_correct"],
        )
        if any(
            report["criteria"][name][k.removeprefix("ordinary_")] is not v
            for k, v in condition.items()
        ):
            raise ValueError("71M individual threshold flags disagree")
        by_light[name] = all(condition.values())
    if not all(by_light.values()) or report["ordinary_visible_pass"] is not True:
        raise ValueError(
            f"{arm} failed one or more 71M ordinary cutoff and light thresholds"
        )
    return by_light


def bind(panel, ordinary, refs):
    inputs = ordinary / "payload"
    manifest = inputs / "manifest.json"
    completed = read(ordinary / "results/complete.json")
    mp = sha(manifest)
    if completed != dict(stamp=mp, parents=list(ARMS), layouts=256, step=100000):
        raise ValueError("Incomplete 71M primary study")
    pinned = read(Path(__file__).with_name("routing_inputs.json"))
    if read(panel / "frozen-inputs.json") != pinned:
        raise ValueError("Changed local freeze record")
    verify(panel / "motion-route-qa.json", pinned["route_qualification"])
    verify(
        panel / "code/docs/2026-11-29-screened-phase-routing.md",
        pinned["scorer_protocol"],
    )
    verify(manifest, pinned["ordinary_manifest"])
    verify(ordinary / "frozen-protocol.md", pinned["ordinary_protocol"])
    verify(panel / "code/docs/2026-11-28-screened-transfer.md", SCREEN_PROTOCOL)
    verify(panel / "reserved/manifest.json", pinned["panel_manifest"])
    verify(panel / "qualification.json", pinned["qualification"])
    verify(panel / "reserved/scenes.tar", pinned["panel_archive"])
    meta = read(manifest)
    listed = read(panel / "reserved/manifest.json")["rows"]
    old = {row["seed"] for row in meta["rows"]}
    current = {row["seed"] for row in listed}
    if (
        len(old) != 256
        or len(current) != 256
        or any(v // 1000000 != 71 for v in old)
        or any(v // 1000000 != 72 for v in current)
        or (old & current)
    ):
        raise ValueError("Invalid or overlapping open and screened inventories")
    specs = {k: meta[k] for k in ("anchors", "parents", "located", "varied")}
    if any(specs[k] != pinned[k] for k in specs):
        raise ValueError("Model identities differ from preregistered 71M inputs")
    specs.update(
        rule="rgb_gt10_last3_outside_hopper",
        step=100000,
        screened_protocol=SCREEN_PROTOCOL,
        ordinary_manifest=mp,
        panel_manifest=pinned["panel_manifest"],
        panel_archive=pinned["panel_archive"],
        ordinary_gate={},
        evidence={},
    )
    for arm in ARMS:
        raw = ordinary / f"results/{arm}.json"
        report = ordinary / f"analysis-{arm}.json"
        cert = read(ordinary / f"{arm}-100000-provenance.json")
        if cert != dict(
            parent=arm,
            step=100000,
            treatment="routed",
            sha256=dict(
                manifest=mp,
                scores=sha(raw),
                complete=sha(ordinary / "results/complete.json"),
                analysis=sha(report),
            ),
        ):
            raise ValueError("Incorrect 71M score certificate")
        specs["ordinary_gate"][arm] = check_gate(read(raw), read(report), arm, mp)
        specs["evidence"][arm] = dict(
            raw=sha(raw),
            summary=sha(report),
            complete=sha(ordinary / "results/complete.json"),
        )
        if set(meta["parents"][arm]) != {"args.json", "weights_100000.pt"}:
            raise ValueError("Incomplete parent record")
        for key, digest in meta["parents"][arm].items():
            verify(refs / arm / key, digest)
        for kind, stem in (
            ("anchors", "anchor"),
            ("located", "located"),
            ("varied", "varied"),
        ):
            record = meta[kind][arm]
            if kind != "anchors":
                identity = FOCUS if kind == "located" else PHASE_MANIFEST
                expected = hashlib.sha256((identity + arm).encode()).hexdigest()
                if record["stamp"] != expected:
                    raise ValueError("Wrong head treatment or training stamp")
            verify(inputs / f"{arm}-{stem}.pt", record["sha256"])
    target = panel / "qualified-routing"
    files = [
        f"{arm}-{stem}.pt" for arm in ARMS for stem in ("anchor", "located", "varied")
    ]
    if target.exists():
        if read(target / "weights.json") != specs or any(
            sha(target / k) != sha(inputs / k) for k in files
        ):
            raise ValueError("Conflicting prior released binding")
    else:
        with TemporaryDirectory(dir=panel) as tmp:
            stage = Path(tmp) / "binding"
            stage.mkdir()
            for k in files:
                shutil.copyfile(inputs / k, stage / k)
            (stage / "weights.json").write_text(json.dumps(specs, indent=2))
            stage.rename(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("panel", "ordinary", "refs"):
        parser.add_argument(k, type=Path)
    a = parser.parse_args()
    bind(a.panel, a.ordinary, a.refs)
    print(
        "Verified every 71M ordinary cutoff, light and parent, selected-head identity, and 72M qualification."
    )
