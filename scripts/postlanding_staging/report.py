"""Archive registered gates, all fixed controls, and paired differences across open/opaque."""

from pathlib import Path
import json
import sys
import numpy as np
from jepatrain.placement_eval import intervals
from site_choice_score import trial_measures

r = Path(sys.argv[1]).resolve()


def read(p):
    return json.loads(p.read_text())


def ci(x):
    return f"{100*x[0]:.1f} [{100*x[1]:.1f}, {100*x[2]:.1f}]"


def tabl(c, rs):
    return "\n".join(
        [
            "| " + " | ".join(c) + " |",
            "|" + "|".join("---" for _ in c) + "|",
            *["| " + " | ".join(map(str, row)) + " |" for row in rs],
        ]
    )


open_scores = []
opaque_scores = []
gains = []
windows = []
diffviews = []
brief = {}
routing = []
route_counts = {}
for seed in (0, 1):
    arm = f"plain{seed}"
    part = brief[arm] = {}
    by_stage = {}
    for stage in ("open", "opaque"):
        result = r / f"{stage}-results"
        if not (r / f"{stage}-audit.json").exists():
            continue
        record = read(result / f"{arm}-summary.json")["summary"]
        part[stage] = {
            "gates": record["gates"],
            "intact_absolute": record["intact_absolute"],
            "paired": record["paired"],
            "windows": record["estimates"],
        }
        if stage == "opaque":
            part[stage].update(
                attribution=record["attribution"],
                attribution_pass=record["attribution_pass"],
            )
        rows = [
            row
            for i in range(0, 256, 16)
            for row in read(result / f"{arm}-{i:03}.json")["rows"]
        ]
        by_stage[stage] = {
            h: trial_measures(np.array([row[h]["late"] for row in rows]))
            for h in ("starting", "permuted", "intact")
        }
        rates = {
            win: np.sum([row["routes"][win] for row in rows], axis=0).tolist()
            for win in rows[0]["routes"]
        }
        if stage in route_counts and route_counts[stage] != rates:
            raise ValueError(
                "Input routing differed between parents for one physical panel"
            )
        if stage not in route_counts:
            route_counts[stage] = rates
            routing.extend([stage, win, *counts] for win, counts in rates.items())
        if stage == "opaque":
            for h in ("permuted", "starting"):
                z = record["paired"]["intact_minus_" + h]
                gains.append(
                    [
                        seed,
                        "Intact minus " + h,
                        ci(z["incoming"]),
                        ci(z["return_correct"]),
                        ci(z["balanced_presence"]),
                        ci(z["site"]),
                    ]
                )
        for h in ("intact", "permuted", "starting"):
            info = record["estimates"][h]
            late = info["late"]
            revealed = info["visible"]
            score = [
                seed,
                h,
                *[
                    ci(late[k])
                    for k in ("incoming", "return_correct", "balanced_presence", "site")
                ],
            ]
            score += [ci(v) for v in late["site_by_route"]]
            if stage == "opaque":
                opaque_scores.append(
                    score
                    + [
                        ci(
                            record["paired"][h + "_late_minus_static"][
                                "balanced_presence"
                            ]
                        ),
                        ci(
                            record["paired"][h + "_late_minus_carry"][
                                "balanced_presence"
                            ]
                        ),
                    ]
                )
            else:
                open_scores.append(score + [ci(v) for v in revealed["site_by_route"]])
            if h == "intact":
                for win, v in info.items():
                    windows.append(
                        [
                            seed,
                            stage,
                            win,
                            *[
                                ci(v[k])
                                for k in (
                                    "incoming",
                                    "return_correct",
                                    "balanced_presence",
                                    "site",
                                )
                            ],
                        ]
                    )
    if len(by_stage) == 2:
        for h in by_stage["open"]:
            a, b = [by_stage[z][h] for z in ("opaque", "open")]
            delta = {
                k: intervals(a[k] - b[k])
                for k in ("incoming", "return_correct", "site")
            }
            delta["balanced_presence"] = intervals(
                (
                    a["incoming"]
                    + a["return_correct"]
                    - b["incoming"]
                    - b["return_correct"]
                )
                / 2
            )
            part.setdefault("opaque_minus_open", {})[h] = delta
            diffviews.append(
                [
                    seed,
                    h,
                    *[
                        ci(delta[k])
                        for k in (
                            "incoming",
                            "return_correct",
                            "balanced_presence",
                            "site",
                        )
                    ],
                ]
            )
cost = {}
for stage in ("open", "opaque"):
    f = r / f"status-{stage}.log"
    if f.exists():
        cost[stage] = json.loads(f.read_text().split("\nheartbeat:")[0])["spent"]
out = dict(parents=brief, cost=cost, moving_counts_by_stage=route_counts)
(r / "endpoint-summary.json").write_text(json.dumps(out, indent=1))
parts = [
    "## Open qualification on the 6.50 s natural movie",
    "Values are percentages. Brackets show 95% whole-layout bootstrap intervals. Revealed and movie site columns give both individual site choices.",
    tabl(
        [
            "Seed",
            "Composite",
            "Incoming",
            "Return",
            "Balanced",
            "Site",
            "Movie site A",
            "Movie site B",
            "Revealed site A",
            "Revealed site B",
        ],
        open_scores,
    ),
]
if opaque_scores:
    parts += [
        "## Opaque primary decisions",
        tabl(
            [
                "Seed",
                "Composite",
                "Incoming",
                "Return",
                "Balanced",
                "Site",
                "Movie site A",
                "Movie site B",
                "Movie minus static, pp",
                "Movie minus carry, pp",
            ],
            opaque_scores,
        ),
        "## Paired late opaque training contrasts",
        tabl(
            [
                "Seed",
                "Difference",
                "Incoming, pp",
                "Return, pp",
                "Balanced, pp",
                "Site, pp",
            ],
            gains,
        ),
        "## Opaque minus physically matched open",
        tabl(
            [
                "Seed",
                "Composite",
                "Incoming, pp",
                "Return, pp",
                "Balanced, pp",
                "Site, pp",
            ],
            diffviews,
        ),
    ]
parts += [
    "## Intact composite across observed windows",
    tabl(["Seed", "View", "Window", "Incoming", "Return", "Balanced", "Site"], windows),
]
parts += [
    "## Routing on the observed input",
    "Each cell counts how often the fixed routing rule used the moving head among 256 layouts. The two parents agree on every count. Each remaining input uses the corresponding late head.",
    tabl(["View", "Input", "Return", "Incoming A", "Incoming B"], routing),
]
(r / "result-tables.md").write_text("\n\n".join(parts) + "\n")
print(
    "cost", cost, "open", [[k, v["open"]["intact_absolute"]] for k, v in brief.items()]
)
if opaque_scores:
    print(
        "opaque",
        [
            [k, v["opaque"]["intact_absolute"], v["opaque"]["attribution_pass"]]
            for k, v in brief.items()
        ],
    )
