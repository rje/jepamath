import argparse, json
from pathlib import Path
import numpy as np
from motion_grouping.analyze import describe


def analyze(root):
    out = {}
    ids = [
        r["seed"]
        for f in sorted((root / "test").glob("cell-*/manifest.json"))
        for r in json.loads(f.read_text())["rows"]
    ]
    draws = np.random.default_rng(189309).integers(128, size=(10000, 128))
    for s in (0, 1):
        with np.load(root / "results" / f"plain{s}.npz") as z:
            x = z["scores"]
            assert np.array_equal(ids, z["ids"]) and x.shape == (128, 2, 4, 4)
        out[s] = {}
        for j, cam in enumerate(("color", "gray")):
            cams = {}
            out[s][cam] = cams
            for i, count in enumerate((5, 6)):
                q, p, m, join = np.moveaxis(x[:, j, 2 * i : 2 * i + 2], -1, 0)
                assert (q == count).all() and (m <= np.minimum(p, q)).all()
                measures = dict(
                    exact=p == q,
                    every_mask=(q == p) & (q == m),
                    under=p < q,
                    joined=join,
                )
                v = {}
                cams[count] = v
                for stage, name in enumerate(("far", "near")):
                    v[name] = {
                        k: describe(a[:, stage], draws) for k, a in measures.items()
                    }
                v["far_minus_near_every_mask"] = describe(
                    measures["every_mask"][:, 0].astype(float)
                    - measures["every_mask"][:, 1],
                    draws,
                )
                v["near_minus_far_joined"] = describe(join[:, 1] - join[:, 0], draws)
        delta = out[s]["color"][6]["far_minus_near_every_mask"]
        out[s]["primary_pass"] = delta[0] >= 0.1 and delta[1] > 0
        print(s, delta, out[s]["primary_pass"])
    (root / "summary.json").write_text(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    analyze(**vars(p.parse_args()))
