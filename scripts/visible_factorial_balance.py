"""Freeze a contrast distribution that balances simple visual alternatives before model scoring."""

import argparse
import json
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, eye, kron, vstack, hstack

from jepatrain.placement_eval import intervals
from site_choice_score import wins


def independent_trials(values):
    result = []
    for low in (0, 1):
        by_class = []
        for count in (low, low + 1):
            q = values[count, :, 0]
            a = np.abs(q[:, None, None] - values[low, None, :, 1:]).mean(-1)
            b = np.abs(q[:, None, None] - values[low + 1, None, :, 1:]).mean(-1)
            gap = b[:, None, :] - a[:, :, None]
            by_class.append(wins(gap if count == low else -gap))
        result.append(by_class)
    return np.asarray(result)


def balance(values):
    # rows: scalars, layouts, settings. Each layout has the same total weight in this class.
    cues, n, contrasts = values.shape
    if contrasts != 64:
        raise ValueError("Four query and bank setting combinations expected")
    size = n * contrasts
    base = 1 / contrasts
    identity = eye(size, format="csr")
    z = csr_matrix((cues, size))
    scores = csr_matrix(values.reshape(cues, size) / n)
    # Minimize absolute distance from uniform comparison weights, keeping each cue near chance.
    limits = vstack(
        [
            hstack([scores, z]),
            hstack([-scores, z]),
            hstack([identity, -identity]),
            hstack([-identity, -identity]),
        ],
        format="csr",
    )
    rhs = np.r_[
        np.full(cues, 0.525),
        np.full(cues, -0.475),
        np.full(size, base),
        np.full(size, -base),
    ]
    norm = kron(eye(4 * n, format="csr"), np.ones((1, 16)), format="csr")
    result = linprog(
        np.r_[np.zeros(size), np.ones(size)],
        A_ub=limits,
        b_ub=rhs,
        A_eq=hstack([norm, csr_matrix((4 * n, size))]),
        b_eq=np.full(4 * n, 0.25),
        bounds=[(0, 4 / contrasts)] * size + [(0, None)] * size,
        method="highs",
    )
    if not result.success:
        raise ValueError(f"Scalar balancing is infeasible: {result.message}")
    weights = result.x[:size].reshape(n, contrasts)
    achieved = (values * weights[None]).sum(-1)
    if (
        np.max(np.abs(achieved.mean(1) - 0.5)) > 0.02500001
        or np.max(np.abs(weights.sum(1) - 1)) > 1e-8
    ):
        raise ValueError("Weight verification failed")
    return weights, achieved


def compute(report, pairs=(0, 1)):
    rec = report["records"]
    n = report["layouts"]
    controls = list(report["balanced_bank_accuracy"])
    names = [k for k in controls if k != "rgb_components"]
    hits = {
        k: np.stack(
            [
                independent_trials(a)
                for a in np.asarray([r[k] for r in rec]).reshape(n, 3, 4, 5)
            ]
        )
        for k in controls
    }
    weights = np.empty((n, len(pairs), 2, 4, 4, 4))
    summaries = {}
    for j, pair in enumerate(pairs):
        for cls in (0, 1):
            values = np.stack([hits[k][:, pair, cls].reshape(n, 64) for k in names])
            w, acc = balance(values)
            weights[:, j, cls] = w.reshape(n, 4, 4, 4)
            summaries[f"{pair+2}-{pair+3}_true{cls+pair+2}"] = {
                k: intervals(v) for k, v in zip(names, acc, strict=True)
            }
    counts = (weights * hits["rgb_components"][:, list(pairs)]).sum((-3, -2, -1))
    return dict(
        layouts=n,
        controls=names,
        pairs=[(2 + p, 3 + p) for p in pairs],
        by_class=summaries,
        min_rgb_component_class=float(counts.mean(0).min()),
        mean_effective_comparisons_per_layout=float(
            (1 / (weights**2).sum((-3, -2, -1))).mean()
        ),
        weights=weights.tolist(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("report", type=Path)
    p.add_argument("--three-four", action="store_true")
    a = p.parse_args()
    print(
        json.dumps(
            compute(json.loads(a.report.read_text()), (1,) if a.three_four else (0, 1)),
            allow_nan=False,
        )
    )
