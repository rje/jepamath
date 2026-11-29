"""Class-conditional frozen bank matching with paired layout bootstrap intervals."""

import argparse
import json
from pathlib import Path
import numpy as np


def interval(values, draws):
    return [
        float(values.mean()),
        *np.quantile(values[draws].mean(1), [0.025, 0.975]).tolist(),
    ]


def describe(rows, draws):
    return {
        k: interval(v, draws)
        for k, v in (
            ("three", rows[:, 0]),
            ("four", rows[:, 1]),
            ("balanced", rows.mean(1)),
        )
    }


def opposed(hits, shortcut, draws):
    # Accuracy conditional on the shortcut giving the wrong answer. Resample its denominator too.
    eligible = shortcut == 0
    axes = tuple(range(1, eligible.ndim - 1))
    den = eligible.sum(axis=axes)
    correct = (hits * eligible).sum(axis=axes)
    out = {}
    for i, cls in enumerate(("three", "four")):
        num = correct[:, i]
        n = den[:, i]
        count = int(n.sum())
        record = dict(trials=count, layouts=int((n > 0).sum()), accuracy=None)
        if count:
            sizes = n[draws].sum(1)
            ok = sizes > 0
            record["accuracy"] = [
                float(num.sum() / count),
                *np.quantile(
                    num[draws].sum(1)[ok] / sizes[ok], [0.025, 0.975]
                ).tolist(),
            ]
        out[cls] = record
    return out


def analyze(root):
    within = np.load(root / "confirmation/residual.npz")
    cross = np.load(root / "cross-confirm/cross-cues.npz")
    cue = within["hits"][..., 0]
    other = cross["hits"][..., 0]
    assert cue.shape == (256, 5, 2) and other.shape == (128, 2, 5, 2)
    rng = np.random.default_rng(145879)
    draws = [rng.integers(n, size=(10000, n)) for n in (256, 128)]
    r0, r1 = draws
    result = {
        "shortcut": {
            "within": describe(cue.mean(1), r0),
            "cross": describe(other.mean((1, 2)), r1),
        },
        "seeds": {},
    }
    for seed in range(2):
        f = np.load(root / "results" / f"plain{seed}.npz")
        assert np.array_equal(f["ordinary"], within["seeds"])
        for family, idkey in [("dominant", "left"), ("dispersed", "right")]:
            assert np.array_equal(f[family], cross[idkey])
        out = {}
        raw = {}
        for method in ("original", "fixed", "shifted", "resizing", "native"):
            matrices = []
            for typ, shape in [("within", (256, 5, 2)), ("cross", (128, 2, 5, 2))]:
                m = f[typ + "_" + method]
                assert m.shape == shape and np.isfinite(m).all()
                signed = m * np.array([1, -1])
                matrices.append((signed > 0) + 0.5 * (signed == 0))
            a, b = matrices
            wr = a.mean(1)
            cr = b.mean((1, 2))
            out[method] = dict(
                within=describe(wr, r0),
                cross=describe(cr, r1),
                dominant_to_dispersed=describe(b[:, 0].mean(1), r1),
                dispersed_to_dominant=describe(b[:, 1].mean(1), r1),
                within_opposed=opposed(a, cue, r0),
                cross_opposed=opposed(b, other, r1),
                within_minus_shortcut=describe(wr - cue.mean(1), r0),
                cross_minus_shortcut=describe(cr - other.mean((1, 2)), r1),
            )
            raw[method] = (wr, cr)
        result["seeds"][str(seed)] = dict(
            methods=out,
            shifted_minus_original={
                k: describe(raw["shifted"][i] - raw["original"][i], draws[i])
                for i, k in enumerate(("within", "cross"))
            },
        )
    (root / "summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    for seed, s in result["seeds"].items():
        print(
            seed,
            [
                (
                    k,
                    round(v["within"]["balanced"][0] * 100, 1),
                    round(v["cross"]["balanced"][0] * 100, 1),
                )
                for k, v in s["methods"].items()
            ],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    analyze(p.parse_args().root)
