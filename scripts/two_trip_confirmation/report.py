"""Export complete window, conditional-bit, four-way and starting-inventory results."""

import argparse
import json
from pathlib import Path
from postlanding_score import read
from postlanding_rules import PARENTS
from paired_future_train import atomic_json

ROOT = Path("/mnt/data/jepamath/two-trip-score")


def ci(x):
    return f"{x[0]*100:.1f} [{x[1]*100:.1f}, {x[2]*100:.1f}]"


def table(cols, rows):
    return "\n".join(
        [
            "| " + " | ".join(cols) + " |",
            "|" + "|".join("---" for _ in cols) + "|",
            *["| " + " | ".join(map(str, r)) + " |" for r in rows],
        ]
    )


def report(family):
    r = ROOT
    results = r / f"results-{family}"
    if (
        not (r / f"audit-{family}.log").is_file()
        or not (r / f"audit-{family}.log").stat().st_size
    ):
        raise ValueError("Awaiting verified local raw audit")
    end = read(results / "complete.json")
    book = json.loads((r / f"status-{family}.log").read_text().split("\nheartbeat:")[0])
    assert (
        book["outcome"] == "done"
        and book["episodes"][-1]["end_reason"] == "job exited 0"
    )
    amount = book["spent"]
    ep = book["episodes"][-1]
    parts = []
    details = {}
    overall = []
    groups = []
    deltas = []
    keys = (
        "first_loaded",
        "first_empty",
        "second_loaded",
        "second_empty",
        "first_balanced",
        "second_balanced",
        "four_way_pattern",
        "four_way_final_count",
    )
    for i, p in enumerate(PARENTS):
        s = read(results / f"{p}-summary.json")["summary"]
        details[p] = s
        if s["passed"] != end["parents"][p]["passed"]:
            raise ValueError("Unmatched parent result")
        for w, x in s["windows"].items():
            overall.append([i, w, *[ci(x[k]) for k in keys]])
        for n, stage in s["starting_inventory"].items():
            for w, x in stage.items():
                groups.append([i, n, w, *[ci(x[k]) for k in keys]])
        deltas.append(
            [
                i,
                ci(s["full_minus_trip_removed"]["first"]),
                ci(s["full_minus_trip_removed"]["second"]),
                s["passed"],
            ]
        )
    cols = [
        "Seed",
        "View",
        "First loaded",
        "First empty",
        "Second loaded",
        "Second empty",
        "First balanced",
        "Second balanced",
        "Four-way pattern",
        "Four-way final count",
    ]
    parts.extend(
        [
            "## Full history and controls",
            table(cols, overall),
            "## Full movie advantage, percentage points",
            table(
                [
                    "Seed",
                    "First bit vs second trip only",
                    "Second bit vs first trip only",
                    "All criteria",
                ],
                deltas,
            ),
            "## Starting inventory",
            table(["Seed", "Starting stock", *cols[1:]], groups),
        ]
    )
    (r / f"tables-{family}.md").write_text("\n\n".join(parts) + "\n")
    atomic_json(
        r / f"endpoint-summary-{family}.json",
        dict(
            family=family,
            replicated=end["both_pass"],
            by_parent=details,
            spend=amount,
            machine=ep["machine"],
            rate=ep["rate"],
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("family", choices=["direct", "history"])
    a = p.parse_args()
    report(a.family)
