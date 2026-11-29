"""Whole-layout inference with the preregistered weights and shared bootstrap draws."""

import json, argparse
from pathlib import Path
import numpy as np
from inventory_static.qualify import RULES
from site_choice_score import wins


def analyze(root):
    q = json.loads((root / "test-qualification.json").read_text())
    assert q["valid"]
    controls = np.load(root / "test-controls.npz")
    w = controls["weights"]
    n = len(w)
    ids = controls["seeds"]
    assert n == 256
    draws = np.random.default_rng(125341).integers(n, size=(10000, n))

    def summary(x):
        low, high = np.quantile(x[draws].mean(1), [0.025, 0.975])
        return list(map(float, [x.mean(), low, high]))

    def both(x):
        return {
            "three": summary(x[:, 0]),
            "four": summary(x[:, 1]),
            "balanced": summary(x.mean(1)),
        }

    shortcut = controls["hits"][RULES.index(q["winner"]), :, 3, :, :]
    baseline = (shortcut * w).sum(-1)
    area_wrong = (controls["hits"][0, :, 3, :, :] == 0) * w
    result = {}
    for parent in ("plain0", "plain1"):
        a = np.load(root / "results" / (parent + ".npz"))
        assert np.array_equal(a["seeds"], ids)
        scores = {}
        report = {}
        for method in [
            m for m in ("native", "true", "shuffled", "original") if m in a.files
        ]:
            m = a[method].reshape(n, 4, 2, 64)
            assert np.isfinite(m).all()
            h = wins(m * np.array([1.0, -1.0])[None, None, :, None])
            v = (h * w[:, None]).sum(-1)
            scores[method] = v
            cells = {}
            for k, label in enumerate("ABCD"):
                cells[label] = dict(
                    weighted=both(v[:, k]),
                    uniform=both(h[:, k].mean(-1)),
                    confusion=[
                        {
                            "choose_three": int((x > 1e-12).sum()),
                            "choose_four": int((x < -1e-12).sum()),
                            "ties": int((abs(x) <= 1e-12).sum()),
                        }
                        for x in m[:, k].transpose(1, 0, 2)
                    ],
                )
            effect = {
                title: both(v[:, i] - v[:, j])
                for title, i, j in [
                    ("A_minus_B", 0, 1),
                    ("A_minus_C", 0, 2),
                    ("B_minus_D", 1, 3),
                    ("C_minus_D", 2, 3),
                ]
            }
            effect["interaction"] = both(v[:, 0] - v[:, 1] - v[:, 2] + v[:, 3])
            gain = both(v[:, 3] - baseline)
            cond = {}
            for c in (0, 1):
                weights = area_wrong[:, c]
                inc = weights.sum(-1) > 0
                vals = (h[inc, 3, c] * weights[inc]).sum(-1) / weights[inc].sum(-1)
                ix = np.random.default_rng(125742 + c).integers(
                    len(vals), size=(10000, len(vals))
                )
                cond[str(c + 3)] = {
                    "layouts": int(inc.sum()),
                    "accuracy": [
                        float(vals.mean()),
                        *np.quantile(vals[ix].mean(1), [0.025, 0.975]).tolist(),
                    ],
                }
            passed = (
                all(cells["D"]["weighted"][c][1] > 0.75 for c in ("three", "four"))
                and gain["balanced"][1] > 0
            )
            report[method] = dict(
                cells=cells,
                effects=effect,
                over_shortcut=gain,
                D_area_wrong=cond,
                passed=bool(passed),
            )
        report["true_minus_shuffled"] = {
            label: both(scores["true"][:, k] - scores["shuffled"][:, k])
            for k, label in enumerate("ABCD")
        }
        if "original" in scores:
            report["true_minus_original"] = {
                k: both(scores["true"][:, i] - scores["original"][:, i])
                for i, k in enumerate("ABCD")
            }
            report["movement_improvement"] = {}
            for k in "BD":
                delta = report["true_minus_original"][k]["balanced"]
                shuffled = report["true_minus_shuffled"][k]["balanced"]
                report["movement_improvement"][k] = bool(
                    delta[0] >= 0.03 and delta[1] > 0 and shuffled[1] > 0
                )
            report["joint_transfer_pass"] = (
                report["movement_improvement"]["D"] and report["true"]["passed"]
            )
        result[parent] = report
    out = dict(
        layouts=n,
        shortcut=q["winner"],
        shortcut_score=both(baseline),
        parents=result,
        copy_control="passed on every bank exemplar at both seeds",
        order=["estimate", "lower_95", "upper_95"],
    )
    (root / "results.json").write_text(json.dumps(out, indent=2, allow_nan=False))
    for p, d in result.items():
        for k in ("native", "true", "shuffled"):
            print(
                p,
                k,
                [
                    (
                        round(x["weighted"]["three"][0] * 100, 1),
                        round(x["weighted"]["four"][0] * 100, 1),
                    )
                    for x in d[k]["cells"].values()
                ],
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    analyze(p.parse_args().root)
