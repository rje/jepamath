"""Summarize visible count classes separately and check simple physical and pixel explanations."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from jepatrain.placement_eval import intervals
from site_choice_score import wins


def choices(gaps):
    # layout × count pair × query class × eight candidate exemplars.
    a = np.asarray(gaps)
    if a.ndim != 4 or a.shape[1:] != (2, 2, 8) or not np.isfinite(a).all():
        raise ValueError("Unexpected visible choices")
    means = a.reshape(len(a), 2, 2, 2, 4).mean(-1)
    low = wins(means[:, :, 0, 1] - means[:, :, 0, 0])
    high = wins(means[:, :, 1, 0] - means[:, :, 1, 1])
    return {
        str(n): dict(
            lower=intervals(low[:, i]),
            higher=intervals(high[:, i]),
            both=intervals(low[:, i] * high[:, i]),
            balanced=intervals((low[:, i] + high[:, i]) / 2),
        )
        for i, n in enumerate((2, 3))
    }


def qualify(root, family):
    count = 64 if family in (92, 94) else 4
    rows = []
    excl = Counter()
    for cell in range(4):
        m = json.loads((root / f"cell-{cell}/manifest.json").read_text())
        if len(m["rows"]) != count:
            raise ValueError("Incomplete cell")
        excl.update(m["layout_exclusions"])
        for row in m["rows"]:
            p = root / row["file"]
            if (
                row["cell"] != cell
                or row["seed"] // 1_000_000 != family
                or hashlib.sha256(p.read_bytes()).hexdigest() != row["sha256"]
            ):
                raise ValueError("Input provenance")
            rows.append(row)
    if len({r["seed"] for r in rows}) != len(rows):
        raise ValueError("Repeated layout")
    observations = [r["observations"] for r in rows]
    correct = np.array(
        [[v["count"] == v["rgb_components"] for v in obs] for obs in observations]
    )
    controls = {}
    for key in (
        "area_m2",
        "perimeter_m",
        "min_object_area",
        "max_object_area",
        "rgb_area",
        "rgb_perimeter",
        "rgb_span",
        "rgb_components",
    ):
        s = np.asarray([[v[key] for v in obs] for obs in observations]).reshape(
            len(rows), 2, 10
        )
        controls[key] = choices(np.abs(s[:, :, :2, None] - s[:, :, None, 2:]))
    return dict(
        family=family,
        layouts=len(rows),
        displays=int(correct.size),
        correct_visible_inventories=int(correct.sum()),
        qualified=bool(correct.all()),
        layout_accuracy=intervals(correct.mean(1)),
        layout_exclusions=dict(excl),
        controls=controls,
    )


def models(root):
    p = root / "reserved/manifest.json"
    m = json.loads(p.read_text())
    stamp = hashlib.sha256(p.read_bytes()).hexdigest()
    out = {}
    for parent in ("plain0", "plain1"):
        blocks = [
            json.loads(p.read_text())
            for p in sorted((root / "results").glob(f"{parent}-*.json"))
        ]
        if not blocks or any(
            b["stamp"] != stamp or b["parent"] != parent for b in blocks
        ):
            raise ValueError("Wrong score blocks")
        rows = [r for b in blocks for r in b["rows"]]
        if [r["seed"] for r in rows] != [r["seed"] for r in m["rows"]]:
            raise ValueError("Wrong or incomplete inventory")
        out[parent] = {}
        for metric in ("corresponding", "pooled"):
            x = choices([r["scores"][metric] for r in rows])
            passed = all(
                v[cls][1] > 0.75 for v in x.values() for cls in ("lower", "higher")
            )
            out[parent][metric] = dict(by_lower_count=x, passed=passed)
    return dict(manifest_sha256=stamp, parents=out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--family", type=int, choices=(91, 92, 93, 94))
    a = p.parse_args()
    print(
        json.dumps(
            qualify(a.root, a.family) if a.family else models(a.root),
            allow_nan=False,
            indent=2,
        )
    )
