"""Calculate paired whole-layout changes and first verify the original native controls."""

import argparse
import json
from pathlib import Path
import numpy as np
from jepatrain.placement_eval import intervals
from postlanding_rules import identity, verify_block, verify_rows
from postlanding_score import read
from site_choice_score import trial_measures
from paired_future_train import atomic_json
from parent_crosscheck import sha

STAGES = ("opaque", "open")
ARMS = ("plain0", "plain1")
MILESTONES = (5000, 30000, 100000)
NAMES = ("starting", *(f"{m}-{k}" for m in ("intact", "permuted") for k in MILESTONES))
METRICS = ("incoming", "return_correct", "balanced_presence", "site", "site_by_route")
WINS = ("late", "still_late")


def calc(d):
    if d.shape != (256, 3, 3) or not np.isfinite(d).all():
        raise ValueError("Incomplete layout distances")
    a = trial_measures(d)
    a["balanced_presence"] = (a["incoming"] + a["return_correct"]) / 2
    return {k: a[k] for k in METRICS}


def compare(p, q):
    return {k: intervals(p[k] - q[k]) for k in METRICS}


def summarize(root):
    prior = root.parent / "postlanding-80m"
    spec = read(prior / "weights/weights.json")
    m = read(root / "weights/manifest.json")
    blocks = root / "results"
    done = read(blocks / "complete.json")
    stamps = {}
    answers = {}
    raw_hashes = {}
    reproduced = {}
    for stage in STAGES:
        ans = answers[stage] = {}
        meta = read(prior / stage / "manifest.json")
        ids = verify_rows(meta["rows"])
        for arm in ARMS:
            key = f"{arm}-{stage}"
            proof = identity(
                dict(
                    arm=arm,
                    stage=stage,
                    spec=identity(spec),
                    curve=identity(m),
                    panel=identity(meta),
                )
            )
            stamps[key] = proof
            raw = []
            historical = []
            files = []
            for off in range(0, 256, 16):
                p = blocks / f"{key}-{off:03}.json"
                b = read(p)
                verify_block(b, proof, arm, stage, ids[off : off + 16])
                raw.extend(b["rows"])
                files.append(sha(p))
                before = prior / f"{stage}-results" / f"{arm}-{off:03}.json"
                expected = read(prior / f"{stage}-audit.json")["parents"][arm][
                    "raw_block_hashes"
                ][off // 16]
                if sha(before) != expected:
                    raise ValueError("Archived registered raw block changed")
                historical.extend(read(before)["rows"])
            raw_hashes[key] = files
            if [r["seed"] for r in historical] != ids:
                raise ValueError("Retired layout order changed")
            single = {}
            models = {}
            replay = {}
            for name in NAMES:
                windows = {}
                for w in WINS:
                    d = np.asarray([r["scores"][name][w] for r in raw])
                    values = calc(d)
                    windows[w] = values
                    if name == "starting" or name.endswith("-100000"):
                        old_key = name if name == "starting" else name.split("-")[0]
                        d0 = np.asarray([r[old_key][w] for r in historical])
                        before = calc(d0)
                        # Distances can round differently on two accelerator hosts; retain every choice mismatch.
                        replay[f"{name}/{w}"] = dict(
                            max_distance_delta=float(np.max(np.abs(d - d0))),
                            layouts_changing_any_primary_choice=int(
                                np.count_nonzero(
                                    np.logical_or.reduce(
                                        [
                                            np.any(
                                                (values[t] != before[t]).reshape(
                                                    256, -1
                                                ),
                                                axis=1,
                                            )
                                            for t in METRICS
                                        ]
                                    )
                                )
                            ),
                        )
                single[name] = windows
                models[name] = {
                    w: {k: intervals(v) for k, v in windows[w].items()} for w in WINS
                }
                models[name]["late_minus_still"] = compare(
                    windows["late"], windows["still_late"]
                )
            paired = {}
            for low, high in ((5000, 30000), (30000, 100000), (5000, 100000)):
                paired[f"intact-{high}_minus_{low}"] = compare(
                    single[f"intact-{high}"]["late"], single[f"intact-{low}"]["late"]
                )
            for k in MILESTONES:
                paired[f"intact_minus_permuted-{k}"] = compare(
                    single[f"intact-{k}"]["late"], single[f"permuted-{k}"]["late"]
                )
            ans[arm] = dict(estimates=models, paired=paired)
            reproduced[key] = replay
    if done != dict(
        curve=identity(m), models=identity(spec), stamps=stamps, scenes=1024
    ):
        raise ValueError("Missing complete retired-panel records")
    state = read(root.parent / "cloud/state/hidden-one-late-curve.json")
    if state["outcome"] != "done" or any(
        e.get("destroy_pending") or e.get("end") is None for e in state["episodes"]
    ):
        raise ValueError("Unclosed rental")
    result = dict(
        descriptive=True,
        layouts=256,
        models=identity(spec),
        schedules=m["parents"],
        stamps=stamps,
        source_hashes=raw_hashes,
        original_control_replay=reproduced,
        spend=state["spent"],
        stages=answers,
    )
    atomic_json(root / "learning-curve.json", result)
    return result


def report(root, r):
    def ci(t):
        return f"{100*t[0]:.1f} [{100*t[1]:.1f}, {100*t[2]:.1f}]"

    text = [
        "# Direct-experience training curves on the retired 80M panel",
        "",
        "Each entry gives a percentage and its pointwise 95% interval from 10,000 resamples of 256 whole layouts. Differences use the same layout under both forecasts. The two pretrained parents are reported individually.",
        "",
    ]
    for stage in STAGES:
        text.extend(
            [
                f"## {stage.title()} late movie",
                "",
                "| Parent | Resting head | Incoming | Return | Balanced | Site A | Site B | Balanced gain over still, pp |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for arm in ARMS:
            res = r["stages"][stage][arm]
            for name in NAMES:
                b = res["estimates"][name]
                a = b["late"]
                text.append(
                    "| "
                    + " | ".join(
                        [
                            arm,
                            name,
                            ci(a["incoming"]),
                            ci(a["return_correct"]),
                            ci(a["balanced_presence"]),
                            *(ci(v) for v in a["site_by_route"]),
                            ci(b["late_minus_still"]["balanced_presence"]),
                        ]
                    )
                    + " |"
                )
        text.extend(
            [
                "",
                "| Parent | Paired contrast | Δ incoming, pp | Δ return, pp | Δ balanced, pp |",
                "| --- | --- | ---: | ---: | ---: |",
            ]
        )
        for arm in ARMS:
            for name, v in r["stages"][stage][arm]["paired"].items():
                text.append(
                    "| "
                    + " | ".join(
                        [
                            arm,
                            name,
                            *(
                                ci(v[k])
                                for k in (
                                    "incoming",
                                    "return_correct",
                                    "balanced_presence",
                                )
                            ),
                        ]
                    )
                    + " |"
                )
        text.append("")
    checks = [row for a in r["original_control_replay"].values() for row in a.values()]
    text.extend(
        [
            f"All starting and 100k distances were checked against the registered raw data. Largest absolute numerical difference {max(x['max_distance_delta'] for x in checks):.3g}. Total layout/condition records with a different decision {sum(x['layouts_changing_any_primary_choice'] for x in checks)}.",
            "",
            f"One GPU rental covered both stages and both parents. Verified total charge was ${r['spend']:.5f}. The original 100k confirmation and its gates remain the basis for the published decisions.",
        ]
    )
    (root / "learning-curve.md").write_text("\n".join(text) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", type=Path)
    root = p.parse_args().study.resolve()
    report(root, summarize(root))
