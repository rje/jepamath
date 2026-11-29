"""Exercise the frozen token-distance and bank-choice functions on known synthetic cases."""

import numpy as np
import torch
from visible_number_score import distances
from visible_number_results import choices

rng = np.random.default_rng(94)
f = rng.normal(size=(2, 10, 3, 4))
raw = distances(torch.from_numpy(f))
for name in ("pooled", "corresponding"):
    matrix = np.zeros((2, 2, 8))
    for p in range(2):
        for i in range(2):
            for j in range(8):
                a, b = f[p, i], f[p, 2 + j]
                matrix[p, i, j] = (
                    np.abs(a.mean(0) - b.mean(0)).mean()
                    if name == "pooled"
                    else np.abs(a - b).mean()
                )
    np.testing.assert_allclose(raw[name], matrix, rtol=1e-15, atol=1e-15)
f = np.zeros((2, 10, 2, 1))
f[:, :, 0] = 1
f[:, 2:6] = f[:, 2:6, ::-1].copy()
scores = distances(torch.from_numpy(f))
assert np.all(np.asarray(scores["pooled"]) == 0) and np.all(
    np.asarray(scores["corresponding"])[:, :, :4] == 1
)
g = np.zeros((12, 2, 2, 8))
g[:, :, 0, 4:] = 1
g[:, :, 1, :4] = 1
assert all(r["both"] == [1, 1, 1] for r in choices(g).values())
assert all(r["balanced"] == [0.5, 0.5, 0.5] for r in choices(np.zeros_like(g)).values())
print(
    "Independent distance arithmetic, patch permutation, class orientation, bank averaging and ties verified."
)
