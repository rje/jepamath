import argparse, json
from pathlib import Path
import numpy as np
from motion_grouping.analyze import describe
from instance_discovery.analyze import panel


def run(root):
    inputs = json.loads((root / "input-report.json").read_text())
    rng = np.random.default_rng(163488)
    draws = {k: rng.integers(128, size=(10000, 128)) for k in ("box", "cylinder")}
    gates = {}
    for seed in (0, 1):
        res = {}
        dist = []
        with np.load(root / "results" / f"plain{seed}.npz") as z:
            for k in ("box", "cylinder"):
                with np.load(root / f"{k}-inputs.npz") as observed:
                    assert np.array_equal(observed["layouts"], z[k + "_ids"])
                    clean = observed["scores"][:, 1:, 3].astype(bool)
                m = z[k]
                assert m.shape == (128, 3, 7, 6)
                assert (m[:, :, :, 0] == np.arange(7)).all() and (m >= 0).all()
                d = draws[k]
                r = {}
                for i, cond in enumerate(("color", "half", "gray")):
                    x = m[:, i]
                    n, p, h, t, cc, cm = np.moveaxis(x, -1, 0)
                    assert (
                        (h <= np.minimum(n, p)).all()
                        and (t <= np.minimum(n, p)).all()
                        and (cm <= np.minimum(n, cc)).all()
                    )
                    r[cond] = panel(x, d)
                    exact = p[:, 1:] == n[:, 1:]
                    r[cond]["nonempty_exact"] = describe(exact.mean(1), d)
                    success = (exact & clean).sum(1)
                    tot = clean.sum(1)
                    draws_ratio = success[d].sum(1) / tot[d].sum(1)
                    r[cond]["visible_exact"] = (
                        [
                            success.sum() / tot.sum(),
                            *np.quantile(draws_ratio, [0.025, 0.975]).tolist(),
                        ]
                        if tot.sum() > 0
                        else None
                    )
                good = (m[:, :, :, 0] == m[:, :, :, 1])[:, :, 1:].mean(-1)
                delta = good[:, 2] - good[:, 0]
                r["gray_minus_color"] = describe(delta, d)
                dist.append(delta[d].mean(1))
                res[k] = r
            pooled = np.mean(dist, axis=0)
            center = np.mean(
                [res[k]["gray_minus_color"][0] for k in ("box", "cylinder")]
            )
            res["pooled"] = [center, *np.quantile(pooled, [0.025, 0.975]).tolist()]
            res["qualifies"] = bool(
                center <= -0.10
                and res["pooled"][2] < 0
                and all(
                    inputs["shapes"][k]["fraction_objects_visible"] >= 0.95
                    for k in ("box", "cylinder")
                )
            )
            gates[str(seed)] = res
            print(seed, res["pooled"], res["qualifies"])
    (root / "summary.json").write_text(json.dumps(gates, indent=2, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    run(**vars(p.parse_args()))
