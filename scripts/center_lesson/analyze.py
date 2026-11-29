"""Summarize registered static transfer and exploratory held-back stock retrieval."""

import argparse, json
from pathlib import Path
import numpy as np
from site_choice_score import wins
from resize_lesson.analyze import analyze


def run(root):
    d = analyze(root, "fixed", "shifted")
    out = {}
    count = np.arange(8) // 4
    different = ~np.eye(8, dtype=bool)
    for p in d:
        f = np.load(root / "results" / f"{p}-pilot.npz")
        assert len(set(f["seeds"])) == 32
        draws = np.random.default_rng(130543).integers(32, size=(10000, 32))
        o = {}
        for method in ("original", "fixed", "shifted"):
            a = f[method]
            assert a.shape == (32, 2, 8, 8) and np.isfinite(a).all()
            v = {}
            for j, lesson in enumerate(("fixed", "shifted")):
                sim = a[:, j]
                hits = wins(np.diagonal(sim, axis1=1, axis2=2)[:, :, None] - sim)
                v[lesson] = {}
                for k, mask in [
                    ("all", different),
                    ("same_count", different & (count[:, None] == count)),
                    ("different_count", count[:, None] != count),
                ]:
                    x = hits[:, mask].mean(1)
                    v[lesson][k] = [
                        float(x.mean()),
                        *np.quantile(x[draws].mean(1), [0.025, 0.975]).tolist(),
                    ]
            o[method] = v
        out[p] = o
        print(
            p,
            d[p]["gates"],
            [
                (k, round(100 * x["cells"]["D"]["balanced"][0], 1))
                for k, x in d[p]["methods"].items()
            ],
        )
    (root / "retrieval-summary.json").write_text(
        json.dumps(out, indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    run(p.parse_args().root)
