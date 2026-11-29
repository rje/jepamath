"""Paired effect of unrelated objects on zero-shot matching of the same middle stocks."""

import argparse, json
from pathlib import Path
import numpy as np
from inventory_material.analyze import describe


def analyze(root):
    dest = root / "isolation"
    cue = np.load(dest / "confirm/isolation-cues.npz")
    draws = np.random.default_rng(145991).integers(128, size=(10000, 128))
    sides = np.array([1, -1])
    out = {}
    for s in (0, 1):
        f = np.load(dest / "results" / f"plain{s}.npz")
        full = np.load(root / "results" / f"plain{s}.npz")
        for k, z in (("dominant", "left"), ("dispersed", "right")):
            assert np.array_equal(full[k], f[k]) and np.array_equal(f[k], cue[z])
        methods = {}
        for k in ("original", "fixed", "shifted", "resizing", "native"):
            scores = {}
            raw = {}
            for mode in ("middle", "small", "large", "full"):
                m = (
                    full["cross_" + k] if mode == "full" else f[mode + "_" + k]
                ) * sides
                assert m.shape == (128, 2, 5, 2) and np.isfinite(m).all()
                h = (m > 0) + 0.5 * (m == 0)
                raw[mode] = h.mean((1, 2))
                scores[mode] = dict(
                    overall=describe(raw[mode], draws),
                    dominant_to_dispersed=describe(h[:, 0].mean(1), draws),
                    dispersed_to_dominant=describe(h[:, 1].mean(1), draws),
                )
            diffs = {
                a + "_minus_" + b: describe(raw[a] - raw[b], draws)
                for a, b in [
                    ("middle", "full"),
                    ("middle", "small"),
                    ("middle", "large"),
                    ("small", "large"),
                    ("small", "full"),
                    ("large", "full"),
                ]
            }
            d = diffs["middle_minus_full"]["balanced"]
            methods[k] = dict(
                cells=scores,
                differences=diffs,
                primary_pass=bool(d[0] >= 0.05 and d[1] > 0),
            )
        out[s] = methods
    (dest / "summary.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )
    for s, methods in out.items():
        print(
            s,
            [
                (
                    k,
                    [
                        round(v["cells"][m]["overall"]["balanced"][0] * 100, 1)
                        for m in ("middle", "small", "large", "full")
                    ],
                )
                for k, v in methods.items()
            ],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    analyze(p.parse_args().root)
