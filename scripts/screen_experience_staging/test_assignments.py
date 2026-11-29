"""Arithmetic-only checks of draw, future reindexing, patch invariance and route selection."""

import itertools
import numpy as np
import torch
from patch_focus import group_weights
from phase_routing import moving
from screen_experience import draws, target_batch, windows


def check():
    rows, perm = draws(1024, 100000, "cpu")
    rows2, perm2 = draws(1024, 100000, "cpu")
    assert torch.equal(rows, rows2) and torch.equal(perm, perm2)
    assert rows.min() == 0 and rows.max() == 1023
    ref = torch.tensor(list(itertools.permutations(range(3))))
    freq = [
        (perm == p).all(-1).sum().item() / perm.shape[0] / perm.shape[1] for p in ref
    ]
    assert all(abs(f - 1 / 6) < 0.002 for f in freq)
    assert ((perm == torch.arange(3)).all(-1)).any()
    y = torch.arange(8 * 3 * 5 * 4).reshape(8, 3, 5, 4)
    a = target_batch(y, None)
    b = target_batch(y, perm[0])
    assert torch.equal(a[:8], b[:8]) and torch.equal(a[8:], y)
    for i in range(8):
        for j in range(3):
            assert torch.equal(b[i + 8, j], y[i, perm[0, i, j]])
    rng = np.random.default_rng(120)
    q = rng.integers(256, size=(3, 32, 128, 128, 3), dtype=np.uint8)
    box = np.ones((16, 16), bool)
    w, _ = group_weights(q, box, 42, 0)
    for p in itertools.permutations(range(3)):
        wp, _ = group_weights(q[list(p)], box, 42, 0)
        np.testing.assert_array_equal(w, wp)
    h = np.zeros((128, 128), bool)
    h[0, 0] = True
    fr = np.zeros((3, 20, 128, 128, 3), np.uint8)
    fr[0, -1, 0, 1, 0] = 10
    fr[1, -1, 0, 1, 0] = 11
    fr[2, -1, 0, 0, 0] = 255
    assert moving(fr, h).tolist() == [False, True, False]
    win = dict(windows(q, covered=True))
    assert np.array_equal(win["late"], q[:, 7:27])
    assert np.array_equal(win["still_late"], np.repeat(q[:, 26:27], 20, axis=1))
    assert np.array_equal(
        win["carry_then_covered"][:, 10:],
        np.broadcast_to(q[0, 26], (3, 10, 128, 128, 3)),
    )
    print("800,000 opaque assignments, fractions by permutation", freq)
    print(
        "Open identities fixed; six permutations include fixed points; positive targets and all negative banks reindexed consistently. Shared saliency is invariant to route permutation. Strict per-query motion threshold verified on artificial RGB only."
    )


if __name__ == "__main__":
    check()
