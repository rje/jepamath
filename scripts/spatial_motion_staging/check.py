"""Check observable input windows, spatial/pooled equivalence, and bootstrap reproduction."""

import numpy as np
import torch
from jepatrain.placement_eval import intervals
from spatial_motion import SpatialCorrection, motion_energy
from spatial_motion_results import bootstrap_weights, summarize_metrics


def check():
    q = np.zeros((2, 20, 128, 128, 3), dtype=np.uint8)
    q[0, 18, :8, :8] = 255
    q[1, 11, -8:, -8:] = 128
    features = motion_energy(q)
    assert features.shape == (2, 6, 16, 16)
    assert features[0, 0, 0, 0] == 1 and (features[0] != 0).sum() == 1
    assert (
        abs(features[1, 3, -1, -1].item() - 128 / 255) < 1e-7
        and (features[1] != 0).sum() == 1
    )
    torch.manual_seed(830451)
    head = SpatialCorrection(32)
    grid = torch.rand(2, 3, 6, 16, 16)
    toks = torch.tensor([[0, 1, 255], [1, 101, 180]])
    out = head(grid, toks, False)
    pooled = head(grid, toks, True)
    assert out.shape == (2, 3, 3, 32) and torch.equal(out, pooled) and not out.any()
    torch.nn.init.normal_(head.output.weight)
    all_sites = head(grid, torch.arange(256).repeat(2, 1), False)
    pooled = head(grid, toks, True)
    assert torch.allclose(
        pooled, all_sites.mean(2, keepdim=True).expand_as(pooled), atol=1e-6
    )
    assert torch.equal(
        head(grid, toks, False),
        all_sites.gather(2, toks[:, None, :, None].expand(2, 3, 3, 32)),
    )
    rng = np.random.default_rng(6)
    metrics = {
        "binary": rng.integers(0, 3, (512, 2)) / 2,
        "diff": rng.integers(-2, 3, 512) / 4,
    }
    reports = summarize_metrics(metrics, bootstrap_weights())
    assert all(np.array_equal(reports[k], intervals(v)) for k, v in metrics.items())
    print(
        "Lag indices, pixel scaling, spatial gathers, zero initialization, full-grid pooling, and 512-layout bootstrap equivalence passed."
    )


if __name__ == "__main__":
    check()
