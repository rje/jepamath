"""Descriptively compare held-out probe choices with the native and sign-reversed choices."""

import argparse
import json
from pathlib import Path

import numpy as np
from jepatrain.placement_eval import intervals


def compare(probe, native_dir):
    comparisons = {}
    for arm in ("plain0", "plain1"):
        rows = []
        for path in sorted(native_dir.glob(f"{arm}-*.json")):
            rows.extend(json.loads(path.read_text())["rows"])
        if [r["seed"] for r in rows] != probe["seeds"]:
            raise ValueError("mismatched panels")
        for stage, k in (("prediction", "untouched"), ("corrected", "100000")):
            readout = np.asarray(probe["observed_oof"][f"{arm}/{stage}"])
            orders = []
            for light in ("lit", "unshadowed"):
                d = np.asarray([r[light][k]["movie"] for r in rows])
                margin = d[:, :, 0] - d[:, :, 1]
                orders.append(np.sign(margin[:, 1] - margin[:, 0]))
            for sign in (1, -1):
                hits = (1 + sign * np.array(orders).T) / 2
                comparisons[f"{arm}/{stage}/sign{sign}"] = {
                    "native": intervals(hits.mean(1)),
                    "readout_minus_native": intervals((readout - hits).mean(1)),
                }
    return comparisons


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("probe", type=Path)
    p.add_argument("native", type=Path)
    a = p.parse_args()
    print(json.dumps(compare(json.loads(a.probe.read_text()), a.native), indent=1))
