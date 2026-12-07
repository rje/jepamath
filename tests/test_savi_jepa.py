"""Unit and smoke tests for Phase 2 v3 SAVi-JEPA."""

from __future__ import annotations

import contextlib
import copy
import os

import torch

from cloudrun.config import load_job
from jepatrain.savi_jepa import SAViJEPA
from jepatrain.savi_train import SAViTrainedSurprise, compute_savi_jepa_losses, evaluate_savi_binding


def test_savi_jepa_shapes_prefix_and_equivariance():
    torch.manual_seed(0)
    m = SAViJEPA(n_obj_slots=8, slot_dim=32, enc_dim=32, dec_dim=32, dyn_depth=1, dyn_heads=4)
    m.eval()
    clips = torch.randint(0, 256, (2, 16, 64, 64, 3), dtype=torch.uint8)
    inp, sal = m.prepare_frames(clips, frame_stride=2)
    assert inp.shape == (2, 8, 6, 64, 64)
    assert sal.shape == (2, 8, 64, 64)

    # Prefix consistency: zero future leakage
    eps = torch.randn(2, 8, 32)
    full = m.forward_video(inp, init_noise=eps)
    pref = m.forward_video(inp[:, :4], init_noise=eps)
    assert torch.allclose(full["slots"][:, :4], pref["slots"], atol=1e-5)
    assert torch.allclose(full["alpha"][:, :4], pref["alpha"], atol=1e-5)

    # Permutation equivariance of Gaussian slots
    perm = torch.tensor([5, 1, 7, 0, 3, 2, 6, 4])
    full_p = m.forward_video(inp, init_noise=eps[:, perm])
    assert torch.allclose(full["slots"][:, :, perm], full_p["slots"], atol=1e-5)
    assert torch.allclose(full["alpha"][:, :, perm], full_p["alpha"], atol=1e-5)
    assert torch.allclose(full["recon"], full_p["recon"], atol=1e-5)


def test_savi_jepa_loss_and_full_gradients():
    torch.manual_seed(1)
    m = SAViJEPA(n_obj_slots=6, slot_dim=32, enc_dim=32, dec_dim=32, dyn_depth=1, dyn_heads=4)
    tgt = copy.deepcopy(m).requires_grad_(False)
    clips = torch.randint(0, 256, (2, 32, 128, 128, 3), dtype=torch.uint8)
    loss, met = compute_savi_jepa_losses(m, tgt, clips, ctx_steps=8)
    assert torch.isfinite(loss)
    assert 0.0 <= met["alpha_entropy"] <= 1.001
    loss.backward()
    for name, p in m.named_parameters():
        assert p.grad is not None, f"no grad for {name}"
        assert torch.isfinite(p.grad).all(), f"non-finite grad for {name}"


def test_savi_job_config_and_real_probe_smoke():
    job = load_job(os.path.join("cloud", "jobs", "savijepa-v4b-64-s0.toml"))
    assert job.name == "savijepa-v4b-64-s0"
    assert "--auto-resume" in job.command

    probe = "/mnt/data/jepamath/v4b_probe"
    if os.path.isdir(probe):
        m = SAViJEPA(n_obj_slots=10, slot_dim=64, enc_dim=64, dec_dim=64)
        res = evaluate_savi_binding(m, probe, n_clips=2, device="cpu")
        assert res["n_clips"] == 2
        assert 0.0 <= res["alpha_entropy"] <= 1.001

    heldout = "/mnt/data/jepamath/heldout_v4b_128/v4b_triples2000_128.pt"
    if os.path.exists(heldout):
        from jepaeval.twins import reveal_on_triples
        triples = torch.load(heldout, weights_only=False)[:4]
        m = SAViJEPA(n_obj_slots=10, slot_dim=64, enc_dim=64, dec_dim=64)
        sj = SAViTrainedSurprise(m, contextlib.nullcontext(), precision="fp32", device="cpu")
        r = reveal_on_triples(triples, sj, 4.0, log=lambda *_: None)
        assert r["metrics"]["n"] == 4
