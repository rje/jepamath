"""Unit and smoke tests for Phase 2 Slot-JEPA (slot_model, slot_eval, slot_train, cloud job configs)."""

from __future__ import annotations

import copy
import math
import os
import random

import numpy as np
import pytest
import torch

from cloudrun.config import load_job
from jepatrain.slot_eval import fg_ari, slot_diagnostics
from jepatrain.slot_model import (
    SlotJEPA,
    slot_diversity_loss,
    variance_floor_loss,
)
from jepatrain.slot_train import compute_slot_jepa_losses, sample_spatial_keep


def _tiny_model(**kw) -> SlotJEPA:
    defaults = dict(
        img=32,
        patch=8,
        frames=16,
        tubelet=4,
        dim=64,
        depth=2,
        heads=4,
        n_obj_slots=6,
        slot_dim=32,
        dyn_depth=1,
        dyn_heads=4,
        dec_dim=64,
    )
    defaults.update(kw)
    return SlotJEPA(**defaults)


def test_prefix_consistency_no_future_leakage():
    """Encoding a prefix 0..c-1 must produce bit-identical per-step tokens and slots as encoding the full clip."""
    torch.manual_seed(0)
    m = _tiny_model()
    m.eval()
    x = torch.randn(2, 3, 16, 32, 32)
    full = m.encode_video(x)
    pref = m.encode_video(x[:, :, :8])  # first 2 time steps (8 frames)
    assert torch.allclose(full["tokens"][:, :2], pref["tokens"], atol=1e-5)
    assert torch.allclose(full["slots"][:, :2], pref["slots"], atol=1e-5)
    assert torch.allclose(full["attn"][:, :2], pref["attn"], atol=1e-5)


def test_competitive_slot_attention_normalization_and_shapes():
    """Slot attention weights must be non-negative and sum to 1 across K slots at every spatial patch."""
    torch.manual_seed(1)
    m = _tiny_model()
    m.eval()
    x = torch.randn(2, 3, 16, 32, 32)
    h_slot, attn, alpha = m.slot_token_features(x)
    assert h_slot.shape == (2, 4, 16, 32)
    assert attn.shape == (2, 4, 6, 16)
    assert alpha.shape == (2, 4, 6, 16)
    assert (attn >= 0).all() and (alpha >= 0).all()
    assert torch.allclose(attn.sum(dim=2), torch.ones(2, 4, 16), atol=1e-5)
    assert torch.allclose(alpha.sum(dim=2), torch.ones(2, 4, 16), atol=1e-5)


def test_slot_jepa_loss_and_full_gradient_flow():
    """Every online parameter must receive finite gradients under the vision-only Slot-JEPA objective."""
    torch.manual_seed(2)
    m = _tiny_model()
    tgt_enc = copy.deepcopy(m.enc).requires_grad_(False)
    tgt_slots = copy.deepcopy(m.slot_attn).requires_grad_(False)
    tgt_dyn = copy.deepcopy(m.dynamics).requires_grad_(False)

    clips_u8 = torch.randint(0, 256, (2, 16, 32, 32, 3), dtype=torch.uint8)
    clips_norm = clips_u8.permute(0, 4, 1, 2, 3).float() / 255.0
    keep = sample_spatial_keep(random.Random(0), grid=4, mask_ratio=0.25, device="cpu")
    assert keep is not None and keep.shape == (12,)

    loss, metrics = compute_slot_jepa_losses(
        m,
        tgt_enc,
        tgt_slots,
        tgt_dyn,
        clips_norm,
        clips_u8,
        ctx_steps=2,
        keep_spatial=keep,
        change_weight=10.0,
    )
    assert torch.isfinite(loss)
    assert 0.0 <= metrics["attn_entropy"] <= 1.001
    assert metrics["tok_std"] > 0.0

    loss.backward()
    for name, p in m.named_parameters():
        assert p.grad is not None, f"parameter {name} received no gradient"
        assert torch.isfinite(p.grad).all(), f"parameter {name} has non-finite gradient"


def test_anti_collapse_regularizers_behave_as_intended():
    """Constant, uniform-frame, or static-position-only tokens must trigger variance floor; duplicate slots trigger diversity."""
    collapsed = torch.zeros(4, 4, 16, 32)
    static_pos_only = torch.randn(1, 4, 16, 32).expand(4, 4, 16, 32)  # zero batch variance
    uniform_frame = torch.randn(4, 4, 1, 32).expand(4, 4, 16, 32)     # zero spatial variance
    healthy = torch.randn(8, 4, 16, 32) * 1.5
    assert variance_floor_loss(collapsed) > 0.9
    assert variance_floor_loss(static_pos_only) > 0.45
    assert variance_floor_loss(uniform_frame) > 0.45
    assert variance_floor_loss(healthy) < 0.15

    dup_slots = torch.ones(2, 4, 6, 32)
    ortho_slots = torch.eye(6, 32).view(1, 1, 6, 32).expand(2, 4, 6, 32)
    assert slot_diversity_loss(dup_slots) > 0.5
    assert slot_diversity_loss(ortho_slots) == pytest.approx(0.0, abs=1e-6)


def test_fg_ari_exact_and_edge_cases():
    """FG-ARI should be 1.0 on permutation-matched partitions, ~0 on collapsed single-slot, NaN on empty."""
    # Two foreground objects (ids 1 and 2) + background (0)
    gt = np.array([0, 0, 1, 1, 1, 2, 2, 2])
    # Perfect match up to slot index permutation (slot 4 -> obj 1, slot 1 -> obj 2, background ignored)
    pred_perfect = np.array([3, 5, 4, 4, 4, 1, 1, 1])
    assert fg_ari(pred_perfect, gt) == pytest.approx(1.0)

    # All foreground assigned to one slot -> ARI = 0.0
    pred_collapsed = np.zeros_like(gt)
    assert fg_ari(pred_collapsed, gt) == pytest.approx(0.0)

    # Soft masks [K, P]
    soft = np.zeros((6, 8), dtype=np.float32)
    for i, s in enumerate(pred_perfect):
        soft[s, i] = 0.9
    assert fg_ari(soft, gt) == pytest.approx(1.0)

    # Empty foreground -> NaN
    assert math.isnan(fg_ari(pred_perfect, np.zeros_like(gt)))


def test_slot_diagnostics_bounds():
    """Uniform attention -> entropy ~1.0; one-hot attention -> entropy ~0.0."""
    K, P = 8, 16
    unif = torch.full((2, 4, K, P), 1.0 / K)
    d_u = slot_diagnostics(unif)
    assert d_u["attn_entropy"] == pytest.approx(1.0, abs=1e-4)

    onehot = torch.zeros(2, 4, K, P)
    onehot[:, :, 0, :8] = 1.0
    onehot[:, :, 1, 8:] = 1.0
    d_o = slot_diagnostics(onehot)
    assert d_o["attn_entropy"] < 1e-4
    assert d_o["active_slots"] == pytest.approx(2.0)


def test_gaussian_slot_init_is_permutation_equivariant():
    """Permuting initial Gaussian slot noise must exactly permute output slots and masks (no fixed Voronoi slot IDs)."""
    torch.manual_seed(42)
    m = _tiny_model(init_mode="gaussian")
    m.eval()
    x = torch.randn(2, 3, 16, 32, 32)
    eps = torch.randn(2, 6, 32)
    perm = torch.tensor([3, 0, 5, 1, 4, 2])
    out1 = m.encode_video(x, init_noise=eps)
    out2 = m.encode_video(x, init_noise=eps[:, perm])
    assert torch.allclose(out1["slots"][:, :, perm], out2["slots"], atol=1e-5)
    assert torch.allclose(out1["attn"][:, :, perm], out2["attn"], atol=1e-5)


def test_slotjepa_cloud_jobs_load_cleanly():
    """All Phase 2 cloud job configs must parse and include --auto-resume."""
    for name in ("slotjepa-v4b-128-s0", "slotjepa-v4b-128-s1", "slotjepa-v2-v4b-128-s0"):
        path = os.path.join("cloud", "jobs", f"{name}.toml")
        job = load_job(path)
        assert job.name == name
        assert "--auto-resume" in job.command
        assert job.rolling == "ckpt_*.pt"
