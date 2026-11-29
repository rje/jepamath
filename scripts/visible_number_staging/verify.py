"""Verify the two signed score sets, whole-layout bootstrap and strict classwise decision."""

import json
from pathlib import Path
import numpy as np
from visible_number_results import models
from visible_number_staging.audit import read, sha
from paired_future_train import atomic_json


def run(r):
    m = read(r / "reserved/manifest.json")
    done = read(r / "results/complete.json")
    if done != dict(stamp=sha(r / "reserved/manifest.json"), parents=m["parents"]):
        raise ValueError("Missing complete parent identities")
    result = models(r)
    idx = np.random.default_rng(111).integers(0, 256, (10000, 256))

    def interval(v):
        d = v[idx].mean(1)
        return [float(v.mean()), *np.percentile(d, [2.5, 97.5]).tolist()]

    hashes = {}
    for arm in ("plain0", "plain1"):
        rows = []
        h = []
        for i in range(0, 256, 16):
            path = r / "results" / f"{arm}-{i:03}.json"
            block = read(path)
            h.append(sha(path))
            ids = [v["seed"] for v in m["rows"][i : i + 16]]
            assert (
                block["parent"] == arm
                and block["stamp"] == done["stamp"]
                and [v["seed"] for v in block["rows"]] == ids
            )
            rows.extend(block["rows"])
        hashes[arm] = h
        for method in ("pooled", "corresponding"):
            d = np.asarray([q["scores"][method] for q in rows])
            per = {}
            for problem, lower in enumerate((2, 3)):
                a = d[:, problem].reshape(256, 2, 2, 4).mean(-1)
                x = a[:, 0, 1] - a[:, 0, 0]
                y = a[:, 1, 0] - a[:, 1, 1]
                pick = lambda t: np.where(
                    t > 1e-12, 1.0, np.where(t < -1e-12, 0.0, 0.5)
                )
                lo, hi = pick(x), pick(y)
                per[str(lower)] = {
                    key: interval(v)
                    for key, v in {
                        "lower": lo,
                        "higher": hi,
                        "both": lo * hi,
                        "balanced": (lo + hi) / 2,
                    }.items()
                }
            assert result["parents"][arm][method]["by_lower_count"] == per
    state = read(r.parent / "cloud/state/hidden-one-visible-number.json")
    assert state["outcome"] == "done" and all(
        e["end"] and not e["destroy_pending"] for e in state["episodes"]
    )
    result.update(
        raw_block_sha256=hashes,
        qualified_metrics={
            k: all(result["parents"][arm][k]["passed"] for arm in ("plain0", "plain1"))
            for k in ("corresponding", "pooled")
        },
        spent=state["spent"],
    )
    atomic_json(r / "confirmation.json", result)
    print(json.dumps(result["qualified_metrics"]))


if __name__ == "__main__":
    run(Path("/mnt/data/jepamath/visible-number-94m"))
