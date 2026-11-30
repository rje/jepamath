"""Check the four matched endpoint paths and the area and location shortcuts on training stocks."""

import argparse, json
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.ndimage import label, center_of_mass
from scipy.spatial.distance import cdist
from inventory_static.model import read


def audit(root):
    hit = {k: [] for k in ("area", "center")}
    exposure = Counter()
    core = []
    largest = [[], []]
    reject = Counter()
    rows = []
    for m in sorted(root.glob("cell-*/manifest.json")):
        book = read(m)
        reject.update(book["rejected"])
        rows.extend(book["rows"])
        for row in book["rows"]:
            with np.load(m.parent / f"{row['seed']}.npz") as z:
                keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
                vals = {k: [] for k in hit}
                for i, stock in enumerate(row["stocks"]):
                    n = stock["count"]
                    exposure[n] += 1
                    core.append(stock["core"])
                    for timekey in ("r0", "r1"):
                        area = np.square(stock[timekey])
                        assert np.isclose(area[0].sum(), area[1].sum(), rtol=1e-12)
                        for p in (0, 1):
                            largest[p].append(float(area[p].max() / area[p].sum()))
                    for im in z["frames"][i].reshape(4, 128, 128, 3):
                        mask = (
                            abs(im.astype(np.int16) - z["empty"]).max(-1) > 10
                        ) & keep
                        cc, _ = label(mask, np.ones((3, 3)))
                        ids = np.flatnonzero(np.bincount(cc.ravel())[1:] >= 3) + 1
                        assert len(ids) == n
                        vals["area"].append([mask.sum()])
                        vals["center"].append(np.mean(center_of_mass(mask, cc, ids), 0))
                for k, raw in vals.items():
                    x = np.array(raw).reshape(8, 2, 2, -1)
                    choices = []
                    for flip in (0, 1):
                        margins = []
                        for p in (0, 1):
                            d = cdist(x[:, 0, p], x[:, 1, p ^ flip])
                            for paired in (d, d.T):
                                delta = paired - paired.diagonal()[:, None]
                                margins.extend(delta[~np.eye(8, dtype=bool)])
                        v = np.asarray(margins)
                        choices.append(float(((v > 0) + 0.5 * (v == 0)).mean()))
                    hit[k].append(choices)
    assert len(rows) == len({r["seed"] for r in rows})
    summary = dict(
        layouts=len(rows),
        stock_counts=dict(exposure),
        layout_rejections=dict(reject),
        min_core=min(core),
        largest_projected_share_medians=[float(np.median(v)) for v in largest],
        cue_accuracies_steady_then_switched={
            k: np.mean(v, axis=0).tolist() for k, v in hit.items()
        },
    )
    summary["cue_pass"] = all(
        0.45 <= x <= 0.55
        for pair in summary["cue_accuracies_steady_then_switched"].values()
        for x in pair
    )
    (root / "audit.json").write_text(json.dumps(summary, indent=2))
    print(summary, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    audit(**vars(p.parse_args()))
