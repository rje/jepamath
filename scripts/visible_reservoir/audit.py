"""Check visible side-derived relations and main-image correspondence cues from the saved endpoints."""

import argparse
from collections import Counter
from pathlib import Path
import json

import numpy as np
from scipy.ndimage import label
from scipy.spatial.distance import cdist


def check(root, count):
    cells = []
    counts = Counter()
    rejections = Counter()
    cores = []
    visible = []
    side_range = []
    displacement = []
    unique = set()
    for cell in range(4):
        folder = root / f"cell-{cell}"
        book = json.loads((folder / "manifest.json").read_text())
        assert len(book["rows"]) == count
        rates = []
        orders = Counter()
        rejections.update(book["rejected"])
        for row in book["rows"]:
            sid = row["seed"]
            assert sid not in unique
            unique.add(sid)
            with np.load(folder / f"{sid}.npz") as z:
                a = z["frames"].astype(np.int16)
                masks = np.max(abs(a - z["empty"]), -1) > 10
                h = z["hopper"]
                side = masks[:, h].sum(-1)
                state = side >= 8
                assert (
                    side.tolist() == row["side_pixels"]
                    and state.tolist() == row["side_order"]
                )
                assert np.array_equal(
                    np.sort(state[:2]), [False, True]
                ) and np.array_equal(np.sort(state[2:]), [False, True])
                orders[tuple(state.astype(int))] += 1
                side_range.extend(side[state].tolist())
                keep = z["box"].repeat(8, 0).repeat(8, 1) & ~h
                main = masks & keep
                totals = []
                for plane, occ in zip(main, state, strict=True):
                    cc, _ = label(plane, np.ones((3, 3)))
                    n = np.count_nonzero(np.bincount(cc.ravel())[1:] >= 3)
                    assert 2 <= n <= 5
                    counts[int(n)] += 1
                    totals.append(n + int(occ))
                assert totals == [row["total"]] * 4
                center = np.array([np.array(np.where(p)).mean(axis=1) for p in main])
                cues = [main.sum((1, 2))[:, None], center, a[:, keep].reshape(4, -1)]
                rr = []
                exact = state[:2, None] == state[None, 2:]
                for values in cues:
                    d = cdist(values[:2], values[2:], "cityblock")
                    sample = []
                    for m, eq in ((d, exact), (d.T, exact.T)):
                        diff = m[~eq] - m[eq]
                        sample.extend((diff > 0) + 0.5 * (diff == 0))
                    rr.append(float(np.mean(sample)))
                assert np.array_equal(
                    rr, [row["area_score"], row["center_score"], row["pixel_score"]]
                )
                if "movie" in z:
                    assert np.array_equal(z["movie"][z["anchor_ix"]], z["frames"])
                rates.append(rr)
                cores.append(row["min_core"])
                visible.append(row["min_path"])
                displacement.append(row["min_resident_move_m"])
        assert sorted(orders.values()) == [count // 4] * 4
        cells.append(np.mean(rates, axis=0).tolist())
    mean = np.mean(cells, axis=0)
    passed = bool(
        min(cores) >= 8
        and min(visible) >= 8
        and min(displacement) > 0.013
        and np.all((mean >= 0.45) & (mean <= 0.55))
    )
    report = dict(
        layouts=len(unique),
        four_endpoint_trials=len(unique) * 4,
        stock_sizes=counts,
        side_relations_correct=True,
        order_patterns_balanced=True,
        min_core=min(cores),
        min_path=min(visible),
        min_move_m=min(displacement),
        occupied_side_pixel_range=[min(side_range), max(side_range)],
        cue_order=["area", "center", "pixel_similarity"],
        cell_cues=cells,
        mean_cues=mean.tolist(),
        qualification=passed,
        rejections=rejections,
    )
    (root / "audit.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("count", type=int)
    check(**vars(p.parse_args()))
