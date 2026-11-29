"""Registered whole-layout comparison and measured area agreement on each count."""

from pathlib import Path
import argparse, json
import numpy as np
from site_choice_score import wins
from inventory_static.qualify import RULES


def analyze(root, baseline="movement", treatment="resizing"):
    c = np.load(root / "test-controls.npz")
    w = c["weights"]
    ids = c["seeds"]
    assert len(ids) == 256
    q = json.loads((root / "test-qualification.json").read_text())
    assert q["valid"]
    shortcuts = c["hits"]
    area = shortcuts[0, :, 3, :, :]
    perim = (shortcuts[RULES.index(q["winner"]), :, 3] * w).sum(-1)
    draws = np.random.default_rng(129733).integers(256, size=(10000, 256))

    def interval(x):
        return [
            float(x.mean()),
            *np.quantile(x[draws].mean(1), [0.025, 0.975]).tolist(),
        ]

    def describe(x):
        return dict(
            three=interval(x[:, 0]),
            four=interval(x[:, 1]),
            balanced=interval(x.mean(1)),
        )

    out = {}
    for s in (0, 1):
        p = f"plain{s}"
        a = np.load(root / "results" / (p + ".npz"))
        assert np.array_equal(a["seeds"], ids)
        measures = {}
        byarm = {}
        for method in ("original", baseline, treatment, "native"):
            m = a[method].reshape(256, 4, 2, 64)
            assert np.isfinite(m).all()
            h = wins(m * np.array([1, -1])[None, None, :, None])
            cells = (h * w[:, None]).sum(-1)
            measures[method] = cells
            wrong = (area == 0) * w
            assert np.all(wrong.sum(-1) > 0)
            z = (h[:, 3] * wrong).sum(-1) / wrong.sum(-1)
            mask = (area != 0.5) & (h[:, 3] != 0.5)
            ww = w * mask
            agreement = ((h[:, 3] == area) * ww).sum(-1) / ww.sum(-1)
            byarm[method] = dict(
                cells={k: describe(cells[:, i]) for i, k in enumerate("ABCD")},
                area_opposed=describe(z),
                area_agreement=describe(agreement),
            )
        diffs = {
            k: describe(measures[treatment][:, 3] - measures[k][:, 3])
            for k in (baseline, "original")
        }
        delta = diffs["original"]["balanced"]
        hard = byarm[treatment]["cells"]["D"]
        adv = describe(measures[treatment][:, 3] - perim)
        gates = {
            "beats_" + baseline: diffs[baseline]["balanced"][1] > 0,
            "improves_original": delta[0] >= 0.03 and delta[1] > 0,
            "classwise": min(hard[k][1] for k in ("three", "four")) > 0.75,
            "beats_shortcut": adv["balanced"][1] > 0,
        }
        out[p] = dict(methods=byarm, differences=diffs, above_shortcut=adv, gates=gates)
    (root / "summary.json").write_text(json.dumps(out, indent=2, allow_nan=False))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    a = p.parse_args()
    d = analyze(a.root)
    for par, v in d.items():
        print(
            par,
            v["gates"],
            [
                (k, round(x["cells"]["D"]["balanced"][0] * 100, 1))
                for k, x in v["methods"].items()
            ],
        )
