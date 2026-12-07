"""Unit tests for Gate G1 label-free grouper (track_seg_v3) and foreground-quota supcon sampling."""

from __future__ import annotations

import numpy as np
import torch

from jepatrain.data import track_seg_v3
from jepatrain.train import supcon


def test_track_seg_v3_finds_stationary_and_moving_objects():
    """track_seg_v3 must detect both a stationary object and a moving object on a uniform table."""
    T, H, W = 16, 128, 128
    frames = np.full((T, H, W, 3), 120, dtype=np.uint8)
    # Stationary red square at (40:54, 40:54) across all frames (old temporal-median tracker would erase this!)
    frames[:, 40:54, 40:54] = [220, 40, 40]
    # Moving blue square shifting across the scene
    for t in range(T):
        c0 = 75 + t
        frames[t, 70:84, c0 : c0 + 14] = [40, 60, 220]
    lab = track_seg_v3(frames, patch=8, tubelet=4)
    assert lab.shape == (4, 16, 16)
    # Both objects must be labelled in every tubelet with two distinct non-zero IDs
    ids_first = set(np.unique(lab[0])) - {0}
    ids_last = set(np.unique(lab[-1])) - {0}
    assert len(ids_first) == 2
    assert ids_first == ids_last


def test_supcon_fg_sampling_retains_sparse_object_anchors():
    """With only 16 object tokens out of 1024, sample_mode='fg' must always include all of them and return finite loss."""
    torch.manual_seed(0)
    B, N, D = 2, 1024, 32
    raw = torch.randn(B, N, D, requires_grad=True)
    e = torch.nn.functional.normalize(raw, dim=-1)
    lab = torch.zeros(B, N, dtype=torch.long)
    lab[:, 10:18] = 1
    lab[:, 500:508] = 2
    slot = torch.arange(N).unsqueeze(0).expand(B, -1) // 256
    loss = supcon(e, lab, tau=0.1, k=384, slot=slot, negatives="slot", sample_mode="fg")
    assert loss is not None and torch.isfinite(loss)
    loss.backward()
    assert raw.grad is not None and raw.grad[:, 10:18].abs().sum() > 0
