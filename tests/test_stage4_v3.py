"""Unit tests for Program v3 components (action-conditioned predictor, rollout loss, SIGReg, Sym2Phys v3)."""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import eval_stage4  # noqa: E402
from jepagen.stage4 import EQ_OCTUPLE_V3  # noqa: E402
from jepatrain.data import clip_action_id, clip_is_seq  # noqa: E402
from jepatrain.model import Encoder, Predictor  # noqa: E402
from jepatrain.reeval import load_run  # noqa: E402
from jepatrain.train import compute_latent_rollout_loss, moment_match_loss, sigreg_cov_loss  # noqa: E402


def test_action_predictor_zero_init_parity_and_grads():
    torch.manual_seed(0)
    enc = Encoder(img=32, patch=8, dim=64, depth=1, heads=1)
    p0 = Predictor(enc, dim=32, depth=1, heads=1, num_actions=0)
    p4 = Predictor(enc, dim=32, depth=1, heads=1, num_actions=4)
    p4.load_state_dict(p0.state_dict(), strict=False)
    assert float(p4.act_embed.weight.abs().max()) == 0.0

    G = enc.tokens_per_slot
    z = torch.randn(2, 6 * G, enc.dim)
    ctx_idx = torch.arange(6 * G).unsqueeze(0).expand(2, -1)
    tgt_idx = torch.arange(6 * G, 8 * G).unsqueeze(0).expand(2, -1)

    with torch.no_grad():
        out0 = p0(z, ctx_idx, tgt_idx)
        for act_val in (None, torch.tensor([0, 0]), torch.tensor([1, 2])):
            out4 = p4(z, ctx_idx, tgt_idx, act=act_val)
            assert float((out4 - out0).abs().max()) == 0.0

    # Gradients flow specifically into queried action embeddings
    act_q = torch.tensor([1, 2], dtype=torch.long)
    out = p4(z, ctx_idx, tgt_idx, act=act_q)
    out.pow(2).mean().backward()
    g = p4.act_embed.weight.grad
    assert g is not None
    assert float(g[0].abs().max()) == 0.0
    assert float(g[3].abs().max()) == 0.0
    assert float(g[1].abs().max()) > 0.0
    assert float(g[2].abs().max()) > 0.0


def test_load_run_action_backward_and_forward_compat(tmp_path):
    enc = Encoder(img=32, patch=8, dim=64, depth=1, heads=1)
    tgt = Encoder(img=32, patch=8, dim=64, depth=1, heads=1)
    tgt.load_state_dict(enc.state_dict())

    # Legacy num_actions=0 checkpoint without num_actions key
    r0 = tmp_path / "run_v2"
    r0.mkdir()
    (r0 / "args.json").write_text(json.dumps({
        "res": 32, "patch": 8, "dim": 64, "depth": 1, "pred_dim": 32, "pred_depth": 1,
    }))
    p0 = Predictor(enc, dim=32, depth=1, heads=1, num_actions=0)
    torch.save({"enc": enc.state_dict(), "pred": p0.state_dict(), "tgt": tgt.state_dict(), "step": 100}, r0 / "w.pt")
    _, _, loaded0, step0 = load_run(str(r0), "w.pt", device="cpu")
    assert step0 == 100 and loaded0.num_actions == 0

    # Action-conditioned num_actions=4 checkpoint (even if args.json omits num_actions)
    r4 = tmp_path / "run_v3"
    r4.mkdir()
    (r4 / "args.json").write_text(json.dumps({
        "res": 32, "patch": 8, "dim": 64, "depth": 1, "pred_dim": 32, "pred_depth": 1,
    }))
    p4 = Predictor(enc, dim=32, depth=1, heads=1, num_actions=4)
    with torch.no_grad():
        p4.act_embed.weight.fill_(0.125)
    torch.save({
        "enc": enc.state_dict(), "pred": p4.state_dict(), "tgt": tgt.state_dict(),
        "step": 250, "num_actions": 4,
    }, r4 / "w.pt")
    _, _, loaded4, step4 = load_run(str(r4), "w.pt", device="cpu")
    assert step4 == 250 and loaded4.num_actions == 4
    assert torch.allclose(loaded4.act_embed.weight, torch.full_like(loaded4.act_embed.weight, 0.125))


def test_clip_action_id_mapping():
    for k in ("list_fwd", "list", "count"):
        assert clip_action_id({"kind": k}) == 1
    assert clip_action_id({"kind": "list_bwd"}) == 2
    assert clip_action_id({"kind": "phys_arith", "op": "+"}) == 1
    assert clip_action_id({"kind": "phys_arith", "op": "-"}) == 2
    assert clip_action_id({"kind": "sym_arith", "op": "+"}) == 1
    assert clip_action_id({"kind": "sym_arith", "op": "-"}) == 2
    for k in ("given", "sign2glyph", "glyph2sign", "direct_eq"):
        assert clip_action_id({"kind": k, "op": "+"}) == 0
    assert clip_action_id({}) == 0

    for k in ("list_fwd", "list_bwd", "list"):
        assert clip_is_seq({"kind": k}) == 1
    for k in ("sym_arith", "phys_arith", "given", "sign2glyph", "glyph2sign", "count", "direct_eq"):
        assert clip_is_seq({"kind": k}) == 0
    assert clip_is_seq({}) == 0


def test_sigreg_and_latent_rollout_loss():
    torch.manual_seed(1)
    iso = torch.randn(128, 32)
    collapsed = torch.ones(128, 1) @ torch.randn(1, 32) * 0.05
    l_iso = sigreg_cov_loss(iso)
    l_col = sigreg_cov_loss(collapsed)
    assert torch.isfinite(l_iso) and float(l_iso) >= 0.0
    assert float(l_col) > float(l_iso)
    assert float(moment_match_loss(iso, iso)) < 1e-12
    assert float(moment_match_loss(collapsed, iso)) > 0.1

    enc = Encoder(img=32, patch=8, dim=64, depth=1, heads=1)
    tgt = Encoder(img=32, patch=8, dim=64, depth=1, heads=1).requires_grad_(False)
    tgt.load_state_dict(enc.state_dict())
    pred = Predictor(enc, dim=32, depth=1, heads=1, num_actions=4)
    clips_u8 = torch.randint(0, 255, (2, enc.frames, 32, 32, 3), dtype=torch.uint8)
    x = clips_u8.permute(0, 4, 1, 2, 3).float() / 255.0
    act = torch.tensor([1, 2], dtype=torch.long)

    # All non-sequential -> cleanly returns None
    assert compute_latent_rollout_loss(
        enc, pred, tgt, clips_u8, x, act, is_seq=torch.tensor([0, 0]),
        rollout_steps=4, pool_weight=2.0, pool_grid=2, change_weight=50.0,
        sigreg_weight=0.1, dist=lambda d: d.pow(2), k_override=4,
    ) is None

    # Only clip 0 is sequential -> grads flow only into act[0]==1, not act[1]==2
    enc.zero_grad()
    pred.zero_grad()
    loss = compute_latent_rollout_loss(
        enc, pred, tgt, clips_u8, x, act, is_seq=torch.tensor([1, 0]),
        rollout_steps=4, pool_weight=2.0, pool_grid=2, change_weight=50.0,
        sigreg_weight=0.1, dist=lambda d: d.pow(2), k_override=4,
    )
    assert loss is not None and torch.isfinite(loss) and float(loss) > 0.0
    loss.backward()
    assert any(p.grad is not None and float(p.grad.abs().max()) > 0.0 for p in enc.parameters())
    assert pred.out.weight.grad is not None and float(pred.out.weight.grad.abs().max()) > 0.0
    assert pred.act_embed.weight.grad is not None
    assert float(pred.act_embed.weight.grad[1].abs().max()) > 0.0
    assert float(pred.act_embed.weight.grad[2].abs().max()) == 0.0

    # Active-slot auto-detection (k_override=None): synthetic slot changes in clip 0, static clip 1
    synth_u8 = torch.zeros((2, enc.frames, 32, 32, 3), dtype=torch.uint8)
    for sl in range(8):
        synth_u8[0, sl * enc.tubelet : (sl + 1) * enc.tubelet, :16, :16] = sl * 30
    synth_x = synth_u8.permute(0, 4, 1, 2, 3).float() / 255.0
    loss_auto = compute_latent_rollout_loss(
        enc, pred, tgt, synth_u8, synth_x, act, is_seq=torch.tensor([1, 1]),
        rollout_steps=4, pool_weight=2.0, pool_grid=2, change_weight=50.0,
        sigreg_weight=0.1, dist=lambda d: d.pow(2), k_override=None,
    )
    assert loss_auto is not None and torch.isfinite(loss_auto) and float(loss_auto) > 0.0


def test_eq_octuple_v3_and_within_op_eval_helpers():
    assert len(EQ_OCTUPLE_V3) == 8
    ops = [op for op, _, _ in EQ_OCTUPLE_V3]
    cs = [a + b if op == "+" else a - b for op, a, b in EQ_OCTUPLE_V3]
    assert cs == list(range(1, 9))
    assert ops.count("+") == 4 and ops.count("-") == 4
    assert np.mean([c for op, c in zip(ops, cs) if op == "+"]) == 4.5
    assert np.mean([c for op, c in zip(ops, cs) if op == "-"]) == 4.5

    pol = np.array([1.0 if op == "+" else -1.0 for op in ops])
    c_arr = np.array(cs, dtype=float)
    assert abs(float(np.corrcoef(pol, c_arr)[0, 1])) < 1e-12
    assert abs(float(spearmanr(pol, c_arr).statistic)) < 1e-12

    assert eval_stage4._has_pingpong([1, 2, 1, 2]) == 1.0
    assert eval_stage4._has_pingpong([4, 3, 4]) == 1.0
    assert eval_stage4._has_pingpong([1, 2, 3, 4]) == 0.0
    assert eval_stage4._has_pingpong([3, 2, 1]) == 0.0

    # Within-op 4-way: true_c=1 ('-' slot 0) has same-op opposed slots in {6,7} -> indices 5,6
    scores = np.array([0.1, -5.0, -5.0, 0.5, -5.0, 0.4, 0.6, -5.0])  # '+' slots beat '-', but within '-' best is c=1!
    rec = eval_stage4._record_within_op_4way(scores, true_c=1, size_mode="size_opposed", oct_ops=ops, opp_idxs=range(4, 8))
    assert rec["exact"] == 1.0 and rec["pred"] == 1.0 and rec["mae"] == 0.0
    assert rec["pw_within_op_so"] == 1.0
    rows = [rec]
    # Add second op rows so spearman runs cleanly
    for c_val in (2, 3, 5, 8):
        s_dummy = np.zeros(8)
        s_dummy[c_val - 1] = -1.0
        rows.append(eval_stage4._record_within_op_4way(
            s_dummy, true_c=c_val, size_mode="size_opposed", oct_ops=ops,
            opp_idxs=range(4, 8) if c_val <= 4 else range(0, 4),
        ))
    summ = eval_stage4._summarize_within_op_4way(rows)
    assert summ["exact"] == 1.0 and summ["exact_so"] == 1.0 and summ["pairwise_within_op_so"] == 1.0
