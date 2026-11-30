"""Camera-stratified paired retention and absolute reliability on independent trays."""

import argparse, json
from pathlib import Path
import numpy as np
from inventory_static.model import read
from motion_grouping.analyze import describe
from palette_transfer.render import NAMES


def run(root):
    out = {}
    counts = np.arange(7)[None, :]
    rng = np.random.default_rng(287815)
    draw = np.concatenate(
        [rng.integers(32 * c, 32 * c + 32, (10000, 32)) for c in range(4)], axis=1
    )
    for s in (0, 1):
        result = {}
        retained = []
        absolute = []
        for shape in ("box", "cylinder"):
            ids = [
                r["seed"]
                for f in sorted((root / "scenes" / shape).glob("cell-*/manifest.json"))
                for r in read(f)["rows"]
            ]
            with np.load(root / f"{shape}-{s}.npz") as z:
                assert np.array_equal(z["ids"], ids)
                for i, cam in enumerate(("gray", "color")):
                    for j, mat in enumerate(NAMES):
                        records = {}
                        values = {}
                        for arm in ("parent", "coarse", "native"):
                            a = z[arm][:, i, j]
                            assert a.shape == (128, 7, 2)
                            pred, matched = a[..., 0], a[..., 1]
                            complete = (pred == counts) & (matched == counts)
                            values[arm] = complete[:, 1:].mean(1)
                            num = 2 * matched.sum(1)
                            den = (pred + counts).sum(1)
                            bs = num[draw].sum(1) / den[draw].sum(1)
                            records[arm] = dict(
                                complete=describe(values[arm], draw),
                                complete_by_count=[
                                    describe(t, draw) for t in complete.T
                                ],
                                exact_by_count=[
                                    describe(t, draw) for t in (pred == counts).T
                                ],
                                mask_f1=[
                                    float(num.sum() / den.sum()),
                                    *np.quantile(bs, [0.025, 0.975]).tolist(),
                                ],
                            )
                        delta = describe(values["native"] - values["parent"], draw)
                        if cam == "gray" and mat in ("original", "both"):
                            retained.append(delta[1] > -0.05)
                            rec = records["native"]
                            absolute.append(
                                min(v[1] for v in rec["complete_by_count"][1:]) > 0.75
                                and rec["mask_f1"][1] > 0.80
                            )
                        result[f"{shape}_{cam}_{mat}"] = dict(
                            systems=records, native_minus_parent=delta
                        )
        out[s] = dict(panels=result, retained=all(retained), absolute=all(absolute))
        print(s, "retention", all(retained), "absolute", all(absolute), flush=True)
    (root / "summary.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    run(p.parse_args().root)
