"""Unit tests for Stage 5 Dual-Register rendering, datasets, rollout loss, and eval composition."""

from __future__ import annotations

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import eval_stage5_dualreg  # noqa: E402
from jepagen.stage4 import HELD_ADD, HELD_SUB  # noqa: E402
from jepagen.stage5_dualreg import render_dualreg_eval_item, render_dualreg_train_episode  # noqa: E402
from jepagen.symworld import (  # noqa: E402
    SEG_REM_SIGN, SymSceneConfig, SymWorldRenderer, rem_token_mask, render_dualreg_frame,
    render_rem_candidates, render_sign_candidates, sample_sym_scene, sign_token_mask,
)
from jepatrain.data import clip_action_id, clip_is_seq  # noqa: E402
from jepatrain.model import Encoder, Predictor  # noqa: E402
from jepatrain.train import _dualreg_plaque_masks, compute_latent_rollout_loss  # noqa: E402


def test_dualreg_rendering_masks_and_compose():
    cfg = SymSceneConfig()
    for seed in (600_001, 600_007, 600_019):
        rng = np.random.default_rng(seed)
        scene, phys = sample_sym_scene(rng, cfg, include_glyph=True)
        sm = sign_token_mask(scene.camera)
        rm = rem_token_mask(scene.camera)
        assert sm.any() and rm.any()
        assert int((sm & rm).sum()) == 0

        # Verify compose_dualreg matches direct MuJoCo render_dualreg_frame
        split_col = eval_stage5_dualreg._mask_split_col(sm, rm, patch=cfg.patch, width=cfg.width)
        s0_dual = render_dualreg_frame(scene, [], phys, left_sign=0, right_sign=0, cfg=cfg)
        sign_cands = render_sign_candidates(scene, [], phys, cfg=cfg, sign_ids=tuple(range(0, 9)),
                                            show_rem_sign=True, rem_sign_id=0)[:, 0]
        rem_cands = render_rem_candidates(scene, [], phys, cfg=cfg, sign_ids=tuple(range(0, 9)),
                                          left_sign_id=0)[:, 0]
        for acc_id, rem_id in ((2, 4), (6, 2), (5, 0)):
            comp = eval_stage5_dualreg.compose_dualreg(s0_dual, sign_cands, rem_cands, acc_id, rem_id, split_col=split_col)
            direct = render_dualreg_frame(scene, [], phys, left_sign=acc_id, right_sign=rem_id, cfg=cfg)
            mad = float(np.abs(comp.astype(np.float32) - direct.astype(np.float32)).mean())
            assert mad < 1.5, f"compose vs render_dualreg_frame MAD={mad} >= 1.5 at split_col={split_col}"

        # Verify SEG_REM_SIGN segmentation LUT populates cleanly
        r = SymWorldRenderer(scene, [], phys, cfg=cfg, show_rem_sign=True)
        try:
            r.set_sign(3)
            r.set_rem_sign(2)
            _, seg = r.render_frame()
            assert int((seg == SEG_REM_SIGN).sum()) > 100
        finally:
            r.close()


def test_stage5_train_zero_leak_schedules_and_init():
    fr_roll, m_roll = render_dualreg_train_episode(600_100, "dualreg_roll", "+", 2, 2, allow_bg_objects=False)
    assert fr_roll.shape == (32, 128, 128, 3) and fr_roll.dtype == np.uint8
    assert m_roll["seq_acc"] == [0, 2, 3, 4, 4, 4, 4, 4]
    assert m_roll["seq_rem"] == [0, 2, 1, 0, 0, 0, 0, 0]

    fr_sub, m_sub = render_dualreg_train_episode(600_101, "dualreg_roll", "-", 6, 3, allow_bg_objects=False)
    assert fr_sub.shape == (32, 128, 128, 3)
    assert m_sub["seq_acc"] == [0, 6, 5, 4, 3, 3, 3, 3]
    assert m_sub["seq_rem"] == [0, 3, 2, 1, 0, 0, 0, 0]

    fr_hold, m_hold = render_dualreg_train_episode(600_102, "dualreg_hold", "-", 5, 0, allow_bg_objects=False)
    assert fr_hold.shape == (32, 128, 128, 3) and m_hold["c"] == 5 and m_hold["b"] == 0

    # dualreg_init hides rem_palm during glyph slots 0..3 and renders Font A only
    fr_init, m_init = render_dualreg_train_episode(600_103, "dualreg_init", "+", 1, 3, allow_bg_objects=False)
    assert fr_init.shape == (32, 128, 128, 3)
    assert m_init["font_split"] == "A"
    assert m_init["seq_rem"][:4] == [None, None, None, None]
    assert m_init["seq_rem"][4:] == [3, 2, 1, 0]
    assert not ((1, 3) in HELD_ADD or (1, 3) in HELD_SUB)

    # Eval item sanity check (Font B)
    ev = render_dualreg_eval_item(620_001, "+", 2, 4)
    assert ev["font_split"] == "B"
    assert ev["sign_candidates_dual"].shape == (9, 128, 128, 3)
    assert ev["rem_candidates_dual"].shape == (9, 128, 128, 3)
    assert ev["sign_candidates_plain"].shape == (8, 128, 128, 3)
    assert int((ev["sign_tokens"] & ev["rem_tokens"]).sum()) == 0


def test_clip_is_seq_2_and_dualreg_rollout_loss():
    assert clip_action_id({"kind": "dualreg_roll", "op": "+"}) == 1
    assert clip_action_id({"kind": "dualreg_hold", "op": "-"}) == 2
    assert clip_action_id({"kind": "dualreg_init", "op": "+"}) == 1
    assert clip_is_seq({"kind": "dualreg_roll"}) == 2
    assert clip_is_seq({"kind": "dualreg_hold"}) == 2
    assert clip_is_seq({"kind": "dualreg_init"}) == 0

    torch.manual_seed(0)
    enc = Encoder(img=32, patch=8, dim=64, depth=1, heads=1)
    tgt = Encoder(img=32, patch=8, dim=64, depth=1, heads=1).requires_grad_(False)
    tgt.load_state_dict(enc.state_dict())
    pred = Predictor(enc, dim=32, depth=1, heads=1, num_actions=4)

    # Simulate clip 0 (dualreg_roll) with left + right plaque activity in slot 1->2 and static hold in slots 6->7
    clips_u8 = torch.zeros((2, enc.frames, 32, 32, 3), dtype=torch.uint8)
    # Clip 0 slot 1: change left quadrant & right quadrant vs slot 0
    clips_u8[0, 1 * enc.tubelet : 2 * enc.tubelet, :16, :16] = 180
    clips_u8[0, 1 * enc.tubelet : 2 * enc.tubelet, :16, 16:] = 150
    clips_u8[0, 2 * enc.tubelet :, :16, :16] = 220
    clips_u8[0, 2 * enc.tubelet :, :16, 16:] = 90
    x = clips_u8.permute(0, 4, 1, 2, 3).float() / 255.0
    act = torch.tensor([1, 2], dtype=torch.long)

    enc.zero_grad(); pred.zero_grad()
    loss = compute_latent_rollout_loss(
        enc, pred, tgt, clips_u8, x, act, is_seq=torch.tensor([2, 0]),
        rollout_steps=6, pool_weight=2.0, pool_grid=2, change_weight=50.0,
        sigreg_weight=0.1, dist=lambda d: d.pow(2),
    )
    assert loss is not None and torch.isfinite(loss) and float(loss) > 0.0
    loss.backward()
    assert float(pred.act_embed.weight.grad[1].abs().max()) > 0.0
    assert float(pred.act_embed.weight.grad[2].abs().max()) == 0.0

    # Verify _stratified_subset cleanly handles int(limit or 0) for limit=0 and limit=None
    dummy_rows = [{"group": "heldout_add", "c": k} for k in range(1, 5)]
    assert len(eval_stage5_dualreg._stratified_subset(dummy_rows, int(0 or 0), lambda r: (r["group"], r["c"]))) == 4
    assert len(eval_stage5_dualreg._stratified_subset(dummy_rows, int(None or 0), lambda r: (r["group"], r["c"]))) == 4


def test_balanced_mixed_seq1_seq2_loss_and_act_drop_guard():
    torch.manual_seed(2)
    enc = Encoder(img=32, patch=8, dim=64, depth=1, heads=1)
    tgt = Encoder(img=32, patch=8, dim=64, depth=1, heads=1).requires_grad_(False)
    tgt.load_state_dict(enc.state_dict())
    pred = Predictor(enc, dim=32, depth=1, heads=1, num_actions=4)

    # Mixed batch: clip 0 has seq_t=1 (list), clip 1 has seq_t=2 (dualreg)
    clips_u8 = torch.zeros((2, enc.frames, 32, 32, 3), dtype=torch.uint8)
    for b_i in range(2):
        for sl in range(8):
            clips_u8[b_i, sl * enc.tubelet : (sl + 1) * enc.tubelet, :16, :16] = (sl * 30 + b_i * 15) % 255
    x = clips_u8.permute(0, 4, 1, 2, 3).float() / 255.0
    act = torch.tensor([1, 2], dtype=torch.long)

    enc.zero_grad(); pred.zero_grad()
    loss = compute_latent_rollout_loss(
        enc, pred, tgt, clips_u8, x, act, is_seq=torch.tensor([1, 2]),
        rollout_steps=6, pool_weight=2.0, pool_grid=2, change_weight=50.0,
        sigreg_weight=0.1, dist=lambda d: d.pow(2), max_per_type=8,
    )
    assert loss is not None and torch.isfinite(loss) and float(loss) > 0.0
    loss.backward()
    assert float(pred.act_embed.weight.grad[1].abs().max()) > 0.0
    assert float(pred.act_embed.weight.grad[2].abs().max()) > 0.0

    # Guard check: drop_m & (is_seq == 0) keeps both uniform seq (is_seq==1) and dualreg (is_seq==2) conditioned
    is_seq = torch.tensor([0, 1, 2, 2], dtype=torch.long)
    raw_act = torch.tensor([1, 2, 1, 2], dtype=torch.long)
    drop_m = torch.ones_like(raw_act, dtype=torch.bool) & (is_seq == 0)
    guarded = torch.where(drop_m, torch.zeros_like(raw_act), raw_act)
    assert guarded.tolist() == [0, 2, 1, 2]


def test_stage5c_plaque_masks_active_hold_and_seq2_weight():
    sign_m, rem_m = _dualreg_plaque_masks(16, torch.device("cpu"))
    assert sign_m.shape == (256,) and rem_m.shape == (256,)
    assert int(sign_m.sum()) == 25 and int(rem_m.sum()) == 25
    assert int((sign_m & rem_m).sum()) == 0
    s_rc = sign_m.reshape(16, 16)
    r_rc = rem_m.reshape(16, 16)
    assert bool(s_rc[0:5, 2:7].all()) and bool(r_rc[0:5, 9:14].all())

    torch.manual_seed(5)
    enc = Encoder(img=32, patch=8, dim=64, depth=1, heads=1)
    tgt = Encoder(img=32, patch=8, dim=64, depth=1, heads=1).requires_grad_(False)
    tgt.load_state_dict(enc.state_dict())
    pred = Predictor(enc, dim=32, depth=1, heads=1, num_actions=4)

    # Batch: clip 0 = seq1 (active in slots 1..6), clip 1 = seq2 active slot 2 + hold slots 3..7, clip 2 = seq2 all-hold
    clips_u8 = torch.zeros((3, enc.frames, 32, 32, 3), dtype=torch.uint8)
    for sl in range(8):
        clips_u8[0, sl * enc.tubelet : (sl + 1) * enc.tubelet, :16, :16] = (sl * 32) % 255
    clips_u8[1, 1 * enc.tubelet : 2 * enc.tubelet, :16, 16:] = 180
    clips_u8[1, 2 * enc.tubelet :, :16, 16:] = 90
    clips_u8[2, 1 * enc.tubelet :, :16, :16] = 140
    x = clips_u8.permute(0, 4, 1, 2, 3).float() / 255.0
    act = torch.tensor([1, 2, 1], dtype=torch.long)
    is_seq = torch.tensor([1, 2, 2], dtype=torch.long)
    dist = lambda d: d.pow(2)

    enc.zero_grad(); pred.zero_grad()
    loss_70 = compute_latent_rollout_loss(
        enc, pred, tgt, clips_u8, x, act, is_seq,
        rollout_steps=6, pool_weight=2.0, pool_grid=2, change_weight=50.0,
        sigreg_weight=0.1, dist=dist, seq2_weight=0.70,
    )
    assert loss_70 is not None and torch.isfinite(loss_70) and float(loss_70) > 0.0
    loss_70.backward()
    assert float(pred.act_embed.weight.grad[1].abs().max()) > 0.0
    assert float(pred.act_embed.weight.grad[2].abs().max()) > 0.0

    with torch.no_grad():
        loss_00 = compute_latent_rollout_loss(
            enc, pred, tgt, clips_u8, x, act, is_seq,
            rollout_steps=6, pool_weight=2.0, pool_grid=2, change_weight=50.0,
            sigreg_weight=0.1, dist=dist, seq2_weight=0.0,
        )
        loss_100 = compute_latent_rollout_loss(
            enc, pred, tgt, clips_u8, x, act, is_seq,
            rollout_steps=6, pool_weight=2.0, pool_grid=2, change_weight=50.0,
            sigreg_weight=0.1, dist=dist, seq2_weight=1.0,
        )
        loss_seq1_only = compute_latent_rollout_loss(
            enc, pred, tgt, clips_u8[:1], x[:1], act[:1], is_seq[:1],
            rollout_steps=6, pool_weight=2.0, pool_grid=2, change_weight=50.0,
            sigreg_weight=0.1, dist=dist, seq2_weight=0.70,
        )
        loss_seq2_only = compute_latent_rollout_loss(
            enc, pred, tgt, clips_u8[1:], x[1:], act[1:], is_seq[1:],
            rollout_steps=6, pool_weight=2.0, pool_grid=2, change_weight=50.0,
            sigreg_weight=0.1, dist=dist, seq2_weight=0.70,
        )
    assert torch.allclose(loss_00, loss_seq1_only, atol=1e-5)
    assert torch.allclose(loss_100, loss_seq2_only, atol=1e-5)
    assert torch.allclose(loss_70, 0.30 * loss_seq1_only + 0.70 * loss_seq2_only, atol=1e-5)
