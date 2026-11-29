"""Summarize every released endpoint and paired fit contrast without changing the tests."""

from pathlib import Path
import json
import numpy as np
from paired_future_train import atomic_json
from postlanding_score import read
from postlanding_rules import PARENTS
from site_choice_score import trial_measures
from jepatrain.placement_eval import intervals

ROOT = Path("/mnt/data/jepamath/history-confirm")


def ci(x):
    return f"{100*x[0]:.1f} [{100*x[1]:.1f}, {100*x[2]:.1f}]"


def table(cols, rows):
    return "\n".join(
        [
            "| " + " | ".join(cols) + " |",
            "|" + "|".join("---" for _ in cols) + "|",
            *["| " + " | ".join(map(str, r)) + " |" for r in rows],
        ]
    )


def report(root):
    summary = {}
    parts = []
    ledger = {}
    for stage in ("payload", "open", "opaque"):
        state = root / f"status-{stage}.log"
        audit = root / f"audit-{stage}.log"
        result = root / f"{stage}-results"
        if (
            not audit.exists()
            or not audit.stat().st_size
            or not (result / "complete.json").is_file()
        ):
            continue
        end = read(result / "complete.json")
        stats = {p: read(result / f"{p}-summary.json")["summary"] for p in PARENTS}
        episode = json.loads(state.read_text().split("\nheartbeat:")[0])
        if (
            episode["outcome"] != "done"
            or episode["episodes"][-1]["end_reason"] != "job exited 0"
        ):
            raise ValueError("Unverified completed stage")
        ledger[stage] = dict(
            spent=episode["spent"],
            machine=episode["episodes"][-1]["machine"],
            on_demand=episode["episodes"][-1]["on_demand"],
            rate=episode["episodes"][-1]["rate"],
        )
        summary[stage] = dict(complete=end, by_parent=stats)
        learned = []
        controls = []
        paired = []
        for i, p in enumerate(PARENTS):
            s = stats[p]
            for head in ("intact", "permuted", "starting"):
                label = {
                    "intact": "coherent",
                    "permuted": "swapped",
                    "starting": "starting",
                }[head]
                if stage == "payload":
                    res = s["by_method"][head]
                    late = res["windows"]["late"]
                    learned.append(
                        [
                            i,
                            label,
                            *[
                                ci(late[k])
                                for k in (
                                    "loaded_addition",
                                    "empty_unchanged",
                                    "balanced",
                                    "both_correct",
                                    "loaded_ranks_higher",
                                )
                            ],
                            ci(res["late_movie_minus_still_balanced"]),
                        ]
                    )
                    for k, v in res["windows"].items():
                        controls.append(
                            [
                                i,
                                label,
                                k,
                                *[
                                    ci(v[n])
                                    for n in (
                                        "loaded_addition",
                                        "empty_unchanged",
                                        "balanced",
                                    )
                                ],
                            ]
                        )
                else:
                    late = s["estimates"][head]["late"]
                    v = s["estimates"][head]["visible"]
                    learned.append(
                        [
                            i,
                            label,
                            *[
                                ci(late[k])
                                for k in (
                                    "incoming",
                                    "return_correct",
                                    "balanced_presence",
                                )
                            ],
                            *[ci(v) for v in late["site_by_route"]],
                            *[ci(x) for x in v["site_by_route"]],
                            ci(
                                s["paired"][head + "_late_minus_static"][
                                    "balanced_presence"
                                ]
                            ),
                        ]
                    )
                    for k, v in s["estimates"][head].items():
                        controls.append(
                            [
                                i,
                                label,
                                k,
                                *[
                                    ci(v[n])
                                    for n in (
                                        "incoming",
                                        "return_correct",
                                        "balanced_presence",
                                    )
                                ],
                            ]
                        )
            for other in ("permuted", "starting"):
                if stage == "payload":
                    v = s["paired"][other]
                    paired.append(
                        [
                            i,
                            "swapped" if other == "permuted" else other,
                            *[
                                ci(v[k])
                                for k in (
                                    "loaded_addition",
                                    "empty_unchanged",
                                    "balanced",
                                )
                            ],
                        ]
                    )
                else:
                    v = s["paired"]["intact_minus_" + other]
                    paired.append(
                        [
                            i,
                            "swapped" if other == "permuted" else other,
                            *[
                                ci(v[k])
                                for k in (
                                    "incoming",
                                    "return_correct",
                                    "balanced_presence",
                                )
                            ],
                        ]
                    )
        if stage == "payload":
            title = "82M matched-path payload"
            labels = ["Loaded", "Empty", "Balanced"]
            cols = [
                "Seed",
                "Predictor",
                *labels,
                "Pair both correct",
                "Loaded ranks higher",
                "Movie minus still, pp",
            ]
        else:
            title = "83M conventional " + stage
            labels = ["Incoming", "Return", "Balanced"]
            cols = [
                "Seed",
                "Predictor",
                *labels,
                "Movie site A",
                "Movie site B",
                "Revealed site A",
                "Revealed site B",
                "Movie minus still, pp",
            ]
        parts.extend(
            [
                "## " + title,
                table(cols, learned),
                "### Coherent minus control, percentage points",
                table(["Seed", "Control", *labels], paired),
                "### Natural histories and controls",
                table(["Seed", "Predictor", "Input", *labels], controls),
            ]
        )
    if "opaque" in summary:
        rows = []
        for i, p in enumerate(PARENTS):
            raw = {}
            for stage in ("open", "opaque"):
                blocks = [
                    row
                    for begin in range(0, 256, 16)
                    for row in read(root / f"{stage}-results/{p}-{begin:03}.json")[
                        "rows"
                    ]
                ]
                raw[stage] = trial_measures(
                    np.array([r["intact"]["late"] for r in blocks])
                )
            dif = {
                k: raw["opaque"][k] - raw["open"][k]
                for k in ("incoming", "return_correct", "site")
            }
            dif["balanced"] = (dif["incoming"] + dif["return_correct"]) / 2
            rows.append(
                [
                    i,
                    *[
                        ci(intervals(dif[k]))
                        for k in ("incoming", "return_correct", "balanced", "site")
                    ],
                ]
            )
        parts += [
            "## Coherent opaque minus matched open, percentage points",
            table(["Seed", "Incoming", "Return", "Balanced", "Site"], rows),
        ]
    if not parts:
        raise ValueError("No audited result to report")
    atomic_json(root / "endpoint-summary.json", dict(stages=summary, ledger=ledger))
    (root / "result-tables.md").write_text("\n\n".join(parts) + "\n")
    print(
        {
            s: (
                x["complete"]["intact_both_pass"],
                x["complete"].get("attribution_both_pass"),
            )
            for s, x in summary.items()
        },
        ledger,
    )


if __name__ == "__main__":
    report(ROOT)
