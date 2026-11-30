"""Select a reproducible, camera-balanced training bank using only audited image cues."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from visible_reservoir.pilot import build
from visible_reservoir.audit import check


def select(pool, out, count, include_shape=False):
    result = {}
    for cell in range(4):
        src = pool / f"cell-{cell}"
        dst = out / src.name
        dst.mkdir(parents=True, exist_ok=True)
        raw = json.loads((src / "manifest.json").read_text())
        rows = raw["rows"]
        assert len(rows) >= count and count % 4 == 0
        order = np.array([r["side_order"] for r in rows])
        total = np.array([r["total"] for r in rows])
        cues = np.array(
            [
                [r[k] for k in ("area_score", "center_score", "pixel_score")]
                for r in rows
            ]
        )
        if include_shape:
            from visible_reservoir.shape_cues import shape_scores

            shape = [shape_scores(src / f"{r['seed']}.npz", r)[1:] for r in rows]
            cues = np.column_stack((cues, shape))
        weights = [np.ones(len(rows))]
        lo = [count]
        hi = [count]

        def constraint(v, l, h):
            weights.append(v)
            lo.append(l)
            hi.append(h)

        for pattern in np.unique(order, axis=0):
            constraint((order == pattern).all(1), count // 4, count // 4)
        for n in (3, 4, 5):
            constraint(total == n, count // 3, (count + 2) // 3)
        for col in cues.T:
            constraint(col, 0.475 * count, 0.525 * count)
        # Bounded fractional tie-break preserves the preference for smaller total candidate rank.
        rank = np.arange(len(rows), dtype=float) + np.random.default_rng(
            265211 + cell
        ).random(len(rows)) / (2 * len(rows))
        sol = milp(
            rank,
            integrality=np.ones(len(rows)),
            bounds=Bounds(0, 1),
            constraints=LinearConstraint(weights, lo, hi),
            options={"time_limit": 30.0},
        )
        if sol.x is None:
            raise ValueError(f"No feasible bank in camera {cell}: {sol.message}")
        take = sol.x > 0.5
        actual = np.asarray(weights) @ take.astype(int)
        assert np.all(actual >= np.array(lo) - 1e-8) and np.all(
            actual <= np.array(hi) + 1e-8
        )
        selected = [row for row, t in zip(rows, take, strict=True) if t]
        for i, row in enumerate(selected):
            fn = f"{row['seed']}.npz"
            if i == 0:
                frames, again = build(
                    row["seed"],
                    cell,
                    row["total"],
                    row["first_occupied"],
                    row["side_order"][0] != row["side_order"][2],
                )
                with np.load(src / fn) as z:
                    assert np.array_equal(frames["frames"], z["frames"])
                np.savez_compressed(dst / fn, **frames)
            elif not (dst / fn).exists():
                os.link(src / fn, dst / fn)
        (dst / "manifest.json").write_text(
            json.dumps(dict(rows=selected, rejected=raw["rejected"]))
        )
        result[cell] = dict(
            pool=len(rows),
            selected=len(selected),
            pool_cues=cues.mean(0).tolist(),
            selected_cues=cues[take].mean(0).tolist(),
            selected_seeds=[r["seed"] for r in selected],
            solver_status=sol.message,
        )
    (out / "selection.json").write_text(json.dumps(result, indent=2))
    check(out, count)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("pool", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("count", type=int)
    p.add_argument("--include-shape", action="store_true")
    select(**vars(p.parse_args()))
