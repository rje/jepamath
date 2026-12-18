"""Unit tests for Workstream D (D1 Motor-Conditioned Predictor + D2 Residual Self-Distillation)."""

from __future__ import annotations

import os
import sys

import torch
import torch.nn.functional as F

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from jepatrain.model import Encoder, LatentSlotHead, Predictor  # noqa: E402
from jepatrain.train import compute_residual_pseudo_labels, sigreg_cov_loss, slot_masks_to_pseudo_labels, supcon  # noqa: E402


def test_motor_predictor_zero_init_and_gradient_flow():
    torch.manual_seed(0)
    enc = Encoder(img=32, patch=8, frames=16, tubelet=4, dim=64, depth=2, heads=2)
    pred0 = Predictor(enc, dim=32, depth=2, heads=2, num_actions=0, motor_dim=0)
    pred_m = Predictor(enc, dim=32, depth=2, heads=2, num_actions=0, motor_dim=10)
    # Load shared weights
    pred_m.load_state_dict(pred0.state_dict(), strict=False)

    G = enc.tokens_per_slot
    z = torch.randn(2, 2 * G, 64)
    ctx = torch.arange(2 * G).unsqueeze(0).expand(2, -1)
    tgt = torch.arange(2 * G, 4 * G).unsqueeze(0).expand(2, -1)
    motor = torch.randn(2, enc.slots, 10)

    # Zero-initialized motor_mlp output layer preserves step-0 predictions identically
    p0 = pred0(z, ctx, tgt)
    pm = pred_m(z, ctx, tgt, motor=motor)
    assert torch.allclose(p0, pm, atol=1e-6)

    # Gradients flow cleanly through motor_mlp + sigreg_cov_loss
    loss = pm.pow(2).mean() + 0.1 * sigreg_cov_loss(z.reshape(-1, 64))
    loss.backward()
    assert pred_m.motor_mlp[2].weight.grad is not None
    assert float(pred_m.motor_mlp[2].weight.grad.abs().max()) > 0.0


def test_d2_residual_pseudo_labels_and_supcon():
    torch.manual_seed(1)
    enc = Encoder(img=64, patch=8, frames=24, tubelet=4, dim=64, depth=1, heads=2)
    pred = Predictor(enc, dim=32, depth=1, heads=2, motor_dim=10)
    G = enc.tokens_per_slot  # 64 (8x8)
    S = enc.slots  # 6
    B = 2
    n_ctx_s = 4

    z = torch.randn(B, n_ctx_s * G, 64, requires_grad=True)
    h = torch.randn(B, S * G, 64)
    # Inject a coherent spatial-temporal object anomaly at (2:4, 2:4) across slots 1..3 (high residual vs unit noise)
    obj_vec = F.normalize(torch.randn(64), dim=0) * 24.0
    h_grid = h.view(B, S, 8, 8, 64)
    h_grid[:, 1:4, 2:4, 2:4, :] = obj_vec
    h = h_grid.reshape(B, S * G, 64)
    motor = torch.randn(B, S, 10)

    pseudo, fg_frac = compute_residual_pseudo_labels(
        z, h, pred, enc, motor, n_ctx_slots=n_ctx_s, z_thresh=1.2, cos_thresh=0.65,
    )
    assert pseudo.shape == (B, n_ctx_s * G)
    assert fg_frac > 0.01
    # Same track ID should persist across consecutive slots for the coherent object patch
    p_grid = pseudo.view(B, n_ctx_s, 8, 8)
    t1 = int(p_grid[0, 1, 2, 2].item())
    t2 = int(p_grid[0, 2, 2, 2].item())
    assert t1 > 0 and t1 == t2

    head = torch.nn.Linear(64, 32)
    e = F.normalize(head(z), dim=-1)
    ctx = torch.arange(n_ctx_s * G).unsqueeze(0).expand(B, -1)
    loss = supcon(e, pseudo, tau=0.1, k=128, slot=ctx // G, negatives="slot", sample_mode="fg")
    assert loss is not None and torch.isfinite(loss)
    loss.backward()
    assert z.grad is not None and float(z.grad.abs().max()) > 0.0


def test_d3_latent_slot_head_and_pseudo_labels():
    torch.manual_seed(2)
    B, Sc, grid, D = 2, 4, 8, 64
    G = grid * grid
    sh = LatentSlotHead(enc_dim=D, grid=grid, num_slots=8, slot_dim=48, motor_dim=10, iters=2)
    z = torch.randn(B, Sc, G, D, requires_grad=True)
    h = torch.randn(B, Sc, G, D)
    motor = torch.randn(B, 6, 10)
    recon_loss, masks, slots_seq = sh(z, h, motor=motor)
    assert torch.isfinite(recon_loss) and float(recon_loss) > 0.0
    assert masks.shape == (B, Sc, 8, G)
    assert slots_seq.shape == (B, Sc, 8, 48)
    assert torch.allclose(masks.sum(dim=2), torch.ones(B, Sc, G), atol=1e-5)

    # Synthetic sharp masks: slot 0 = background (85%), slot 1 = compact object A (8%), slot 2 = compact object B (7%)
    syn_m = torch.zeros(B, Sc, 8, G)
    syn_m[:, :, 0, :] = 0.9
    syn_m[:, :, 0, :10] = 0.05
    syn_m[:, :, 1, :5] = 0.9
    syn_m[:, :, 2, 5:10] = 0.9
    syn_m = syn_m / syn_m.sum(dim=2, keepdim=True)
    lab, fg_frac = slot_masks_to_pseudo_labels(syn_m, max_bg_frac=0.18, conf_thresh=0.45)
    assert lab.shape == (B, Sc * G)
    assert 0.10 < fg_frac < 0.25
    assert set(lab[0].unique().tolist()) == {0, 2, 3}

    recon_loss.backward()
    assert z.grad is not None and float(z.grad.abs().max()) > 0.0
    assert sh.trans_mlp[1].weight.grad is not None
