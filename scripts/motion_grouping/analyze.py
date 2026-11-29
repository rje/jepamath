"""Independently scored held-out grouping, with whole-layout rather than pixel intervals."""

import argparse, json
from pathlib import Path
import numpy as np


def layout_means(values, selector, owner, total):
    counts = np.bincount(owner[selector], minlength=total)
    sums = np.bincount(owner[selector], weights=values[selector], minlength=total)
    return sums[counts > 0] / counts[counts > 0]


def describe(x, draws):
    return [float(x.mean()), *np.quantile(x[draws].mean(1), [0.025, 0.975]).tolist()]


def run(root):
    out = {}
    for s in range(2):
        d = np.load(root / "results" / f"plain{s}.npz")
        out[s] = {}
        for k in ("box-test", "cylinder-test"):
            test_ids = [
                row["seed"]
                for f in sorted((root / k).glob("cell-*/manifest.json"))
                for row in json.loads(f.read_text())["rows"]
            ]
            assert np.array_equal(d[k + "_ids"], test_ids) and len(set(test_ids)) == 128
            size = d[k + "_size"]
            area = d[k + "_area"]
            owner = d[k + "_owner"]
            close = d[k + "_nearest"] <= 8
            assert np.array_equal(owner, np.repeat(np.arange(128), size))
            selectors = {
                "all": np.ones(len(area), bool),
                "small": area <= 64,
                "near": close,
            }
            selectors.update({f"pieces_{n}": size[owner] == n for n in range(2, 6)})
            r = {}
            for name, sel in selectors.items():
                layouts = len(set(owner[sel]))
                rng = np.random.default_rng(148952)
                draws = rng.integers(layouts, size=(10000, layouts))
                methods = {}
                ious = {}
                for method in ("spatial", "prompt_only"):
                    a = d[k + "_" + method]
                    assert (
                        a.shape == (len(area), 3, 5)
                        and (a[:, :, 4] == area[:, None]).all()
                    )
                    inter, union, pred, spill, truth = np.moveaxis(a, -1, 0)
                    obj = dict(
                        iou=(inter / union).mean(1),
                        recall=(inter / truth).mean(1),
                        neighbor_spill=(spill / np.maximum(pred, 1)).mean(1),
                        empty_prediction=(pred == 0).mean(1),
                    )
                    scores = {
                        measure: layout_means(x, sel, owner, 128)
                        for measure, x in obj.items()
                    }
                    ious[method] = scores["iou"]
                    methods[method] = {
                        measure: describe(x, draws) for measure, x in scores.items()
                    }
                gain = describe(ious["spatial"] - ious["prompt_only"], draws)
                r[name] = dict(
                    objects=int(sel.sum()), layouts=layouts, methods=methods, gain=gain
                )
            a = r["all"]
            out[s][k] = dict(
                groups=r,
                passes=a["methods"]["spatial"]["iou"][1] > 0.70
                and a["gain"][0] >= 0.10
                and a["gain"][1] > 0,
            )
            print(
                s,
                k,
                a["methods"]["spatial"]["iou"],
                a["methods"]["prompt_only"]["iou"],
                a["gain"],
                out[s][k]["passes"],
            )
    (root / "summary.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    run(p.parse_args().root)
