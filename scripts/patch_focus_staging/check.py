"""Check patch token order, temporal averaging, group padding, both loss terms and gradient flow."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from mixed_motion_train import FAMILIES, grouped_loss
from patch_focus import attach_weights, group_weights, groups


def verify(study):
    box = np.array([[1, 0], [1, 1]], dtype=bool)
    q = np.zeros((3, 8, 4, 4, 3), dtype=np.uint8)
    q[0, -4:, :2, :2, :] = 11
    q[1, -4:, :2, :2, :] = 15
    q[2, -4:, :2, :2, :] = 14
    q[0, -4:-2, 2:, 2:, :] = 20
    q[1, -2:, 2:, 2:, :] = 20
    q[2, -4:, 2:, 2:, :] = 10
    q[1, :-4, 2:] = 238
    q[2, -4:, :2, 2:] = 255
    w, perm = group_weights(q, box, 120, 0)
    expected = np.array([2 / 3, 1 / 6, 1 / 6])
    assert np.allclose(w, expected) and np.allclose(sorted(perm), sorted(expected))
    for a, b in zip(group_weights(q[::-1], box, 120, 0), (w, perm), strict=True):
        np.testing.assert_array_equal(a, b)
    fallback = group_weights(q[:1].repeat(2, axis=0), box, 120, 0)
    assert all(np.allclose(v, 1 / 3) for v in fallback)

    rng = torch.Generator().manual_seed(450)
    for routes in (2, 3):
        x = torch.randn(2, routes, 4, 8, generator=rng, requires_grad=True)
        y = torch.randn(2, routes, 4, 8, generator=rng)
        weights = torch.tensor([[0.66, 0.17, 0.17, 0.0], [0.1, 0.2, 0.3, 0.4]])
        d = torch.stack(
            [
                torch.stack(
                    [
                        torch.stack(
                            [
                                sum(
                                    (x[b, i, k] - y[b, j, k]).abs().mean()
                                    * weights[b, k]
                                    for k in range(4)
                                )
                                for j in range(routes)
                            ]
                        )
                        for i in range(routes)
                    ]
                )
                for b in range(2)
            ]
        )
        positives = d.diagonal(dim1=1, dim2=2)
        negatives = [
            F.softplus((positives[b, i] - d[b, i, j]) / 0.03)
            for b in range(2)
            for i in range(routes)
            for j in range(routes)
            if j != i
        ]
        expected_loss = positives.mean() + 0.2 * torch.stack(negatives).mean()
        observed = grouped_loss(x, y, weights)
        assert torch.allclose(observed, expected_loss)
        observed.backward()
        assert x.grad[0, :, 3].count_nonzero() == 0 and x.grad[0, :, :3].norm() > 0

    m = json.loads((study.parent / "mixed-motion/payload/manifest.json").read_text())
    train = {}
    with np.load(study / "payload/weights.npz") as a:
        rows = []
        for family in FAMILIES:
            family_values = [
                a[f"{r['seed']}_{j}"]
                for r in m["rows"]
                if r["split"] == "fit" and r["family"] == family
                for j in range(groups(r))
            ]
            lengths = torch.tensor([x.shape[1] for x in family_values])
            train[family] = {
                "mask": torch.arange(lengths.max())[None, :] < lengths[:, None]
            }
            rows.append(
                dict(
                    family=family,
                    groups=len(family_values),
                    uniform_fallback_or_flat=sum(
                        np.ptp(v[0]) == 0 for v in family_values
                    ).item(),
                    permutation_changes_spatial_assignment=sum(
                        not np.array_equal(v[0], v[1]) for v in family_values
                    ),
                )
            )
    attach_weights(study / "payload", m, train)
    print(json.dumps(rows, indent=2))
    print(
        "Spatial location, temporal averaging, uniform fallback and permutation invariance verified. Positive and all negative weighted losses match explicit binary/triple group oracles with zero padding gradient."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", type=Path)
    verify(p.parse_args().study.resolve())
