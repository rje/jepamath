"""Evaluate unbalanced outline and piece-size cues on exactly the movies shown to the heads."""

import argparse, json
from pathlib import Path
import numpy as np
from inventory_static.model import read
from motion_grouping.analyze import describe
from palette_transfer.components import masks
from quantity_material.cues import describe as geometry


def choice(values, side):
    d = abs(values[:2, None] - values[None, 2:])
    eq = side[:2, None] == side[None, 2:]
    scores = []
    for v, m in ((d, eq), (d.T, eq.T)):
        margin = v[~m] - v[m]
        scores.extend((margin > 0) + 0.5 * (margin == 0))
    return np.mean(scores)


def shape_scores(path, row):
    with np.load(path) as z:
        flags = abs(z["frames"].astype(np.int16) - z["empty"]).max(-1) > 10
        side = flags[:, z["hopper"]].sum(1) >= 8
        keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
        main = flags & keep
        area, outline = geometry(main).T
        extrema = []
        for plane in main:
            pieces = masks(plane, False).sum((1, 2))
            extrema.append([pieces.min(), pieces.max()])
        analyses = [area, outline, *np.asarray(extrema).T]
        scores = [choice(v, side) for v in analyses]
        assert scores[0] == row["area_score"]
        return scores


def run(root):
    out = {}
    for panel in ("balanced-confirm", "fit"):
        values = []
        lengths = []
        for m in sorted((root / panel).glob("cell-*/manifest.json")):
            rows = read(m)["rows"]
            lengths.append(len(rows))
            for row in rows:
                values.append(shape_scores(m.parent / f"{row['seed']}.npz", row))
        n = lengths[0]
        assert lengths == [n] * 4
        rng = np.random.default_rng(266228)
        draws = np.concatenate(
            [rng.integers(c * n, (c + 1) * n, (2000, n)) for c in range(4)], axis=1
        )
        out[panel] = {
            k: describe(v, draws)
            for k, v in zip(
                ("total_area", "total_outline", "smallest", "largest"),
                np.array(values).T,
                strict=True,
            )
        }
        print(panel, out[panel], flush=True)
    (root / "shape-cues.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    run(p.parse_args().root)
