"""Audit the fixed choices and paired, whole-layout uncertainty after inference."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from controls import NAMES
from scenes import HERE, PANELS


def read(path):
    return json.loads(path.read_text())


def write_report(root):
    locks = read(HERE / "locks.json")
    heldout = read(root / "test.json")
    result = {"panels": {}, "raw_sha256": {}}
    draws = np.random.default_rng(1231109).integers(256, size=(10000, 256))

    def interval(values):
        assert len(values) == 256 and np.isfinite(values).all()
        lo, hi = np.quantile(values[draws].mean(axis=1), [0.025, 0.975])
        return list(map(float, [values.mean(), lo, hi]))

    def summarize(margins):
        assert margins.shape == (256, 2) and np.isfinite(margins).all()
        hits = 0.5 + 0.5 * np.sign(margins) * [-1, 1]
        return dict(
            empty=interval(hits[:, 0]),
            loaded=interval(hits[:, 1]),
            balanced=interval(hits.mean(1)),
            ranked=interval(0.5 + 0.5 * np.sign(margins[:, 1] - margins[:, 0])),
            both_strictly_correct=interval((hits == 1).all(1)),
            predictions_by_true_class=[
                dict(
                    empty=int((col < 0).sum()),
                    loaded=int((col > 0).sum()),
                    tie=int((col == 0).sum()),
                )
                for col in margins.T
            ],
        ), hits

    for parent in ("plain0", "plain1"):
        path = root / "results" / (parent + ".npz")
        result["raw_sha256"][parent] = hashlib.sha256(path.read_bytes()).hexdigest()
        with np.load(path) as a:
            assert len(a.files) == len(PANELS) * 5
            for i, panel in enumerate(PANELS):
                assert (
                    heldout[panel]["valid"]
                    and locks["panels"][panel]["digest"] == heldout[panel]["digest"]
                )
                names = NAMES + ("bank_area",)
                raw = a[panel + "_shortcuts"]
                assert raw.shape == (256, 2, len(names)) and set(np.unique(raw)) <= {
                    0,
                    0.5,
                    1,
                }
                for j, name in enumerate(names):
                    np.testing.assert_allclose(
                        raw[:, :, j].mean(), heldout[panel]["scores"][name], atol=1e-8
                    )
                best = locks["panels"][panel]["winner"]
                row = {
                    "selected_shortcut": best,
                    "shortcut": interval(raw[:, :, names.index(best)].mean(1)),
                }
                for name in ("native", "pre", "revealed", "probe"):
                    margins = a[panel + "_" + name]
                    row[name], hits = summarize(margins)
                    if name == "pre":
                        assert np.array_equal(margins[:, 0], margins[:, 1])
                        assert np.all(hits.mean(1) == 0.5)
                    if name == "native":
                        row["gain_over_shortcut"] = interval(
                            hits.mean(1) - raw[:, :, names.index(best)].mean(1)
                        )
                        row["examples"] = {}
                        for cls, k in enumerate(("empty", "loaded")):
                            for val, label in [(0, "miss"), (1, "hit")]:
                                ids = np.flatnonzero(hits[:, cls] == val)
                                if len(ids):
                                    idx = int(ids[0])
                                    row["examples"][k + "_" + label] = {
                                        "layout": idx,
                                        "margin": float(margins[idx, cls]),
                                    }
                row["exposed_pass"] = all(
                    row["revealed"][cls][1] > 0.75 for cls in ("empty", "loaded")
                )
                row["native_pass"] = all(
                    row["native"][cls][1] > 0.75 for cls in ("empty", "loaded")
                )
                row["gain_pass"] = (row["gain_over_shortcut"][1] > 0) if i else None
                row["passed"] = (
                    row["exposed_pass"]
                    and row["native_pass"]
                    and row["gain_pass"] is not False
                )
                result["panels"].setdefault(panel, {})[parent] = row
    result["passed"] = all(
        row["passed"] for panel in result["panels"].values() for row in panel.values()
    )
    (root / "scores.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    write_report(p.parse_args().root)
