"""Estimate predeclared transfer effects using held-out layouts as sampling units."""

import argparse
from pathlib import Path
import json
import numpy as np
from scenes import CORRECT, OP, PANELS

SEEDS = ("plain0", "plain1")
ARMS = ("initial", "staged", "mixed")
SHOTS = (1, 4, 16, 32)
rng = np.random.default_rng(933121)
indices = rng.integers(128, size=(10000, 128))


def ci(v):
    assert v.shape == (128,)
    return [float(v.mean()), *np.quantile(v[indices].mean(1), [0.025, 0.975]).tolist()]


def decisions(diff):
    sign = 2 * CORRECT - 1
    margin = diff * sign
    return np.where(margin > 0, 1.0, np.where(margin < 0, 0.0, 0.5))


def raw(v, token):
    # Choose the demonstrated dictionary entry for each query without exposing its correct option.
    d = np.take_along_axis(
        v, np.broadcast_to(token.reshape(1, 1, 1, 4, 1), v.shape[:-1] + (1,)), axis=-1
    )[..., 0]
    return decisions(d).mean(0)


def summary(path):
    out = {}
    with np.load(path) as z:
        for pan in PANELS:
            shots = {}
            vis = {}
            buffers = {}
            rev = {}
            for a in ARMS:
                v = z[a + "_sign_" + pan]
                assert v.shape == (16, 4, 128, 4, 2) and np.isfinite(v).all()
                buffers[a] = raw(v, OP)
                rev[a] = raw(v, 1 - OP)
                # On the identical starting picture, reversing the signs exchanges correctness exactly.
                assert np.allclose((buffers[a] + rev[a])[:, :, [0, 3]].mean(2), 1.0)
                v = z[a + "_visual_" + pan]
                assert v.shape == (128, 2, 4) and np.isfinite(v).all()
                vis[a] = [ci(decisions(v)[:, i, :].mean(1)) for i in range(2)]
            for i, k in enumerate(SHOTS):
                arm = {}
                for a in ARMS:
                    x = buffers[a][i]
                    r = rev[a][i]
                    arm[a] = dict(
                        full=ci(x.mean(1)),
                        same=ci(x[:, [0, 3]].mean(1)),
                        flank=ci(x[:, [1, 2]].mean(1)),
                        mapping=ci((x - r)[:, [0, 3]].mean(1)),
                        hold=ci(x[:, :2].mean(1)),
                        successor=ci(x[:, 2:].mean(1)),
                    )
                    for reg, label in [(0, "equal_area"), (1, "equal_average_size")]:
                        sub = x[(np.arange(128) // 2) % 2 == reg].mean(1)
                        arm[a][label] = float(sub.mean())
                delta = buffers["staged"][i] - buffers["mixed"][i]
                arm["staged_minus_mixed"] = {
                    "full": ci(delta.mean(1)),
                    "same": ci(delta[:, [0, 3]].mean(1)),
                }
                arm["staged_minus_initial"] = ci(
                    (buffers["staged"][i] - buffers["initial"][i]).mean(1)
                )
                shots[str(k)] = arm
            out[pan] = dict(shots=shots, visual=vis)
    primary = out["depot_far"]["shots"]["4"]
    gates = {key: primary["staged"][key][1] > 0.5 for key in ("same", "flank")}
    gates.update(
        mapping=primary["staged"]["mapping"][1] > 0,
        full_advantage=primary["staged_minus_mixed"]["full"][1] > 0,
        same_advantage=primary["staged_minus_mixed"]["same"][1] > 0,
    )
    return dict(panels=out, checks=gates, passed=all(gates.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    a = parser.parse_args()
    parents = {p: summary(a.root / "results" / f"{p}.npz") for p in SEEDS}
    out = {
        "parents": parents,
        "both_passed": all(v["passed"] for v in parents.values()),
    }
    (a.root / "pilot-results.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )
    for p, v in parents.items():
        print(p, v["checks"])
        for pan, d in v["panels"].items():
            g = d["shots"]["4"]
            print(
                pan,
                [
                    (
                        name,
                        [
                            round(100 * g[name][f][0], 1)
                            for f in ("full", "same", "flank")
                        ],
                    )
                    for name in ARMS
                ],
                "staged-mixed",
                np.round(100 * np.array(g["staged_minus_mixed"]["full"]), 1),
                "visual",
                np.round(np.array(d["visual"]["staged"])[:, 0] * 100, 1),
            )
