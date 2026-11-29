"""Compare parent recipes on the same prospective cross-shape trials and bootstrap layouts."""

from pathlib import Path
import json
import numpy as np
from jepatrain.placement_eval import intervals
from paired_future_train import atomic_json
from shape_transfer.evaluate import summarize
from site_choice_score import wins


def read(p):
    return json.loads(p.read_text())


def measures(root, parent, w, ids):
    rows = []
    for i in range(0, 256, 16):
        rows.extend(read(root / f"{parent}-{i:03}.json")["rows"])
    if [r["seed"] for r in rows] != ids or read(
        root / f"{parent}-summary.json"
    ) != summarize(rows, w):
        raise ValueError("Independent shape report does not reproduce")
    out = {}
    for arm in ("true", "shuffled", "native"):
        a = np.array([r["distances"][arm] for r in rows])
        delta = a[:, :, :, :, 1, None, :] - a[:, :, :, :, 0, :, None]
        out[arm] = (
            wins(delta * np.array([1, -1])[None, None, :, None, None, None])
            * w[:, None]
        ).sum((-3, -2, -1))
    return out


def run():
    r = Path("/mnt/data/jepamath/shape-confirmation")
    plain = r
    with np.load(plain / "inputs/weights.npz") as z:
        w = z["weights"]
        ids = z["seeds"].tolist()
    data = {}
    for i in (0, 1):
        a = measures(plain / "results/plain", f"plain{i}", w, ids)
        b = measures(r / "results/object", f"object{i}", w, ids)
        result = {}
        differences = {arm: b[arm] - a[arm] for arm in a}
        differences["coherent_minus_shuffled_gain"] = differences["true"] - differences["shuffled"]
        for arm, d in differences.items():
            result[arm] = {}
            for j, name in enumerate(
                (
                    "round_to_square",
                    "square_to_round",
                    "round_to_round",
                    "square_to_square",
                )
            ):
                v = d[:, j]
                result[arm][name] = dict(
                    three=intervals(v[:, 0]),
                    four=intervals(v[:, 1]),
                    balanced=intervals(v.mean(-1)),
                )
        result["learned_advantage"] = all(
            result["true"][k]["balanced"][1] > 0
            for k in ("round_to_square", "square_to_round")
        )
        data[str(i)] = result
    atomic_json(r / "paired-shape.json", data)
    print("Verified both recipes' published shape scores on identical trials")


if __name__ == "__main__":
    run()
