"""Unit tests for Workstream D (D1 Motor-Conditioned Predictor + D2 Residual Self-Distillation)."""

from __future__ import annotations

import os
import sys

import torch
import torch.nn.functional as F

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from jepatrain.model import Encoder, LatentSlotHead, Predictor  # noqa: E402
from jepatrain.train import (  # noqa: E402
    compute_ls_pseudo_labels,
    compute_residual_pseudo_labels,
    sigreg_cov_loss,
    slot_masks_to_pseudo_labels,
    supcon,
)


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


def test_d4_ls_pseudo_labels_and_supcon():
    torch.manual_seed(3)
    B, N, D = 2, 512, 64
    # Strong rank-8 background subspace spanning dims 0..15 + tiny noise
    U = torch.randn(B, N, 8)
    V = torch.zeros(B, 8, D)
    V[:, :, :16] = torch.randn(B, 8, 16) * 2.0
    h = torch.bmm(U, V) + 0.05 * torch.randn(B, N, D)
    # Plant two compact orthogonal objects (10 tokens each) in dims orthogonal to the rank-8 background
    obj1 = torch.zeros(D); obj1[16:24] = 3.0
    obj2 = torch.zeros(D); obj2[24:32] = 3.0
    h[:, 10:20] = h[:, 10:20] + obj1
    h[:, 100:110] = h[:, 100:110] + obj2

    lab, fg_frac, mean_ncls = compute_ls_pseudo_labels(
        h, rank=8, z_mad=4.0, min_fg=0.02, max_fg=0.08, cos_thr=0.40
    )
    assert lab.shape == (B, N)
    assert 0.02 <= fg_frac <= 0.08
    assert mean_ncls >= 2.0
    # Both planted objects should be detected with distinct non-zero cluster IDs
    c1 = lab[0, 10:20]
    c2 = lab[0, 100:110]
    assert (c1 > 0).all() and (c2 > 0).all()
    assert int(c1[0]) == int(c1[-1]) and int(c2[0]) == int(c2[-1])
    assert int(c1[0]) != int(c2[0])

    # Spatiotemporal cone splits two identical-appearance objects located far apart on a 16x16 grid
    h_clone = torch.bmm(U, V) + 0.05 * torch.randn(B, N, D)  # N=512 = 2 slots x 16x16
    # Object A at (y=2, x=2..4) and identical Object B at (y=13, x=12..14) across both slots
    for s in range(2):
        h_clone[:, s * 256 + 2 * 16 + 2 : s * 256 + 2 * 16 + 5] += obj1
        h_clone[:, s * 256 + 13 * 16 + 12 : s * 256 + 13 * 16 + 15] += obj1
    lab_sp, _, ncls_sp = compute_ls_pseudo_labels(
        h_clone, rank=8, z_mad=3.5, min_fg=0.02, max_fg=0.08, cos_thr=0.25, grid=16, r0=2.2, v_t=0.5,
    )
    a_id = int(lab_sp[0, 2 * 16 + 2])
    b_id = int(lab_sp[0, 13 * 16 + 12])
    assert a_id > 0 and b_id > 0 and a_id != b_id and ncls_sp >= 2.0

    # SupCon loss + gradient flow with clip negatives & fg sampling
    z = torch.randn(B, N, D, requires_grad=True)
    e = F.normalize(z, dim=-1)
    loss = supcon(e, lab, tau=0.1, k=128, slot=None, negatives="clean", sample_mode="fg")
    assert loss is not None and torch.isfinite(loss)
    loss.backward()
    assert z.grad is not None and float(z.grad.abs().max()) > 0.0


def test_d7_ls_margin_ignore_and_clean_slot_negatives():
    from jepatrain.train import compute_ls_pseudo_labels, supcon

    torch.manual_seed(7)
    B, N, D = 2, 512, 64
    U = torch.randn(B, N, 8)
    V = torch.zeros(B, 8, D)
    V[:, :, :16] = torch.randn(B, 8, 16) * 2.0
    h = torch.bmm(U, V) + 0.05 * torch.randn(B, N, D)
    obj1 = torch.zeros(D); obj1[16:24] = 3.0
    obj2 = torch.zeros(D); obj2[24:32] = 3.0
    h[:, 10:20] += obj1
    h[:, 100:110] += obj2

    lab_std, fg_std, _ = compute_ls_pseudo_labels(h, rank=8, z_mad=4.0, min_fg=0.02, max_fg=0.08, cos_thr=0.40)
    lab_ign, fg_ign, _ = compute_ls_pseudo_labels(
        h, rank=8, z_mad=4.0, min_fg=0.02, max_fg=0.08, cos_thr=0.40, ignore_margin=True
    )
    assert abs(fg_std - fg_ign) < 1e-9
    assert ((lab_ign > 0) == (lab_std > 0)).all()
    n_ign = int((lab_ign == -1).sum())
    n_bg = int((lab_ign == 0).sum())
    # Roughly half of non-FG tokens lie above the median residual -> marked -1
    assert n_ign > 0 and n_bg > 0 and 0.35 < n_ign / (n_ign + n_bg) < 0.65

    # Exact isolation test: -1 tokens and different-ID tokens in ANOTHER slot must have zero effect & zero grad
    # Tokens: [0,1]=obj1 in slot0; [2]=conf_bg (0) in slot0; [3]=ignored (-1) in slot0; [4]=obj2 (2) in slot1
    lab = torch.tensor([[1, 1, 0, -1, 2]], dtype=torch.long)
    slot = torch.tensor([[0, 0, 0, 0, 1]], dtype=torch.long)
    z0 = torch.randn(1, 5, 16, requires_grad=True)
    e0 = F.normalize(z0, dim=-1)
    loss0 = supcon(e0, lab, tau=0.2, k=16, slot=slot, negatives="slot", sample_mode="fg")
    assert loss0 is not None and torch.isfinite(loss0)
    loss0.backward()
    assert float(z0.grad[0, 3].abs().max()) == 0.0   # ignored (-1) token gets zero grad
    assert float(z0.grad[0, 4].abs().max()) == 0.0   # other-slot token gets zero grad
    assert float(z0.grad[0, 2].abs().max()) > 0.0    # same-slot confident BG gets grad

    # Perturbing ignored token [3] or other-slot token [4] leaves loss strictly identical
    z1 = z0.detach().clone()
    z1[0, 3] = torch.randn(16) * 5.0
    z1[0, 4] = torch.randn(16) * 5.0
    loss1 = supcon(F.normalize(z1, dim=-1), lab, tau=0.2, k=16, slot=slot, negatives="slot", sample_mode="fg")
    assert torch.allclose(loss0.detach(), loss1.detach(), atol=1e-6)

    # Same check for _supcon_clean (negatives="clean") with 2 clips
    lab2 = torch.tensor([[1, 1, 0, -1, 2], [1, 1, 0, -1, 2]], dtype=torch.long)
    slot2 = torch.tensor([[0, 0, 0, 0, 1], [0, 0, 0, 0, 1]], dtype=torch.long)
    z2 = torch.randn(2, 5, 16, requires_grad=True)
    loss2 = supcon(F.normalize(z2, dim=-1), lab2, tau=0.2, k=16, slot=slot2, negatives="clean", sample_mode="fg")
    assert loss2 is not None and torch.isfinite(loss2)
    loss2.backward()
    assert float(z2.grad[0, 3].abs().max()) == 0.0   # ignored (-1) gets zero grad even across clips
    assert float(z2.grad[1, 3].abs().max()) == 0.0
    assert float(z2.grad[0, 2].abs().max()) > 0.0

    # Same zero-grad check for D8 mode: slot=None (clip negatives) with -1 ignored margin tokens
    z3 = torch.randn(1, 5, 16, requires_grad=True)
    loss3 = supcon(F.normalize(z3, dim=-1), lab, tau=0.2, k=16, slot=None, negatives="clean", sample_mode="fg")
    assert loss3 is not None and torch.isfinite(loss3)
    loss3.backward()
    assert float(z3.grad[0, 3].abs().max()) == 0.0   # ignored (-1) gets zero grad in clip mode
    assert float(z3.grad[0, 2].abs().max()) > 0.0    # confident BG gets grad
    assert float(z3.grad[0, 4].abs().max()) > 0.0    # cross-slot diff-ID FG cluster gets grad in clip mode


def test_tpu_static_pack_and_static_masks_and_device_helpers():
    import random
    from jepatrain.device import autocast_ctx, max_memory_gb, resolve_device
    from jepatrain.train import compute_ls_pseudo_labels, sample_masks

    # Device helpers on CPU
    dev = resolve_device("cpu")
    assert dev.type == "cpu"
    assert max_memory_gb("cpu") == 0.0
    with autocast_ctx("cpu", dtype=torch.bfloat16, enabled=True):
        out = torch.randn(4, 4) @ torch.randn(4, 4)
    assert out.shape == (4, 4)

    # static_pack=True matches static_pack=False identically (both standard & ignore_margin=True)
    torch.manual_seed(11)
    B, N, D = 2, 512, 64
    U = torch.randn(B, N, 8)
    V = torch.zeros(B, 8, D)
    V[:, :, :16] = torch.randn(B, 8, 16) * 2.0
    h = torch.bmm(U, V) + 0.05 * torch.randn(B, N, D)
    obj1 = torch.zeros(D); obj1[16:24] = 3.0
    obj2 = torch.zeros(D); obj2[24:32] = 3.0
    h[:, 10:20] += obj1
    h[:, 100:110] += obj2

    for ign in (False, True):
        l0, f0, c0 = compute_ls_pseudo_labels(
            h, rank=8, z_mad=3.5, min_fg=0.02, max_fg=0.08, cos_thr=0.40,
            grid=16, r0=2.2, v_t=0.5, ignore_margin=ign, static_pack=False,
        )
        l1, f1, c1 = compute_ls_pseudo_labels(
            h, rank=8, z_mad=3.5, min_fg=0.02, max_fg=0.08, cos_thr=0.40,
            grid=16, r0=2.2, v_t=0.5, ignore_margin=ign, static_pack=True,
        )
        assert torch.equal(l0, l1)
        assert abs(f0 - f1) < 1e-12
        assert abs(c0 - c1) < 1e-12

    # sample_masks(..., static_shapes=True) fixes token counts for short and long tube masks
    slots, grid = 8, 16
    G = grid * grid
    rng = random.Random(42)
    short_counts, long_counts = set(), set()
    for _ in range(100):
        kind, ctx, tg = sample_masks(rng, slots, grid, p_prefix=0.0, static_shapes=True)
        assert len(ctx) + len(tg) == slots * G
        if kind == "short":
            short_counts.add(len(tg))
        elif kind == "long":
            long_counts.add(len(tg))
    assert short_counts == {slots * round(0.65 * G)}
    assert long_counts == {slots * round(0.80 * G)}
