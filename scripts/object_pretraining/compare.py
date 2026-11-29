"""Compute paired parent-recipe effects on archived per-layout distances."""

from pathlib import Path
import json
import numpy as np
from site_choice_score import wins
from jepatrain.placement_eval import intervals
from paired_future_train import atomic_json
from rearrangement.evaluate import report

r = Path("/mnt/data/jepamath/object-pretraining")
other = r.parent / "visible-rearrangements"


def read(p):
    return json.loads(p.read_text())


def get(root, parent, split, w):
    m = read(root / split / "inputs/manifest.json")
    rows = []
    for start in range(0, 256, 16):
        rows.extend(
            read(root / "results" / f"{parent}-{split}-{start:03}.json")["rows"]
        )
    if [v["seed"] for v in rows] != [v["seed"] for v in m["rows"]]:
        raise ValueError("Layout ordering differs")
    if report(rows, w) != read(root / "results" / f"{parent}-{split}.json"):
        raise ValueError("Prior scoring failed replay")
    out = {}
    for name in ("true", "shuffled", "native"):
        d = np.asarray([v[name] for v in rows])
        if w is None:
            out[name] = wins((d[:, :, 1] - d[:, :, 0]) * np.array([1, -1]))
        else:
            d = d.mean(-1)
            delta = d[:, :, :, 1, None, :] - d[:, :, :, 0, :, None]
            out[name] = (
                wins(delta * np.array([1, -1])[None, :, None, None, None]) * w
            ).sum((-3, -2, -1))
    return out


def run():
    results = {}
    for split in ("heldout", "arrays"):
        w = None
        if split == "arrays":
            with np.load(r / "arrays/inputs/weights.npz") as z:
                w = z["weights"]
        results[split] = {}
        for i in (0, 1):
            plain = get(other, f"plain{i}", split, w)
            obj = get(r, f"object{i}", split, w)
            difference = {k: obj[k] - plain[k] for k in plain}
            difference["pairing_gain"] = difference["true"] - difference["shuffled"]
            results[split][str(i)] = {
                k: dict(
                    three=intervals(v[:, 0]),
                    four=intervals(v[:, 1]),
                    balanced=intervals(v.mean(1)),
                )
                for k, v in difference.items()
            }
    atomic_json(r / "paired-comparison.json", results)
    print(
        "All four reference reports reproduced; recomputed paired effects on both panels"
    )


if __name__ == "__main__":
    run()
