"""Unit tests for Stage 4: Grounded Symbolic Arithmetic data, eval, and trainer."""

from __future__ import annotations

import copy
import random

import numpy as np
import torch

from jepatrain.model import Encoder, Predictor
from jepatrain.stage2_train import stage2_step
from jepatrain.stage3_data import EXACT_GLYPH_PIXELS
from jepatrain.stage4_data import (
    ALL_ADD,
    ALL_SUB,
    HELD_OUT_EQS,
    OP_MASKS,
    OP_PANELS,
    TRAIN_EQS,
    render_arithmetic_clip,
)
from jepatrain.stage4_eval import build_stage4_eval_suite, evaluate_stage4
from jepatrain.stage4_train import Stage4Clips, answer_token_mask, sample_stage4_mask


def test_operators_and_equation_split():
    """Operators '+' and '-' must have exact 72 ink px and identical RGB sums; train & held-out must be disjoint."""
    assert int(OP_MASKS["+"].sum()) == EXACT_GLYPH_PIXELS
    assert int(OP_MASKS["-"].sum()) == EXACT_GLYPH_PIXELS
    assert int(OP_PANELS["+"].sum()) == int(OP_PANELS["-"].sum())
    assert not np.array_equal(OP_MASKS["+"], OP_MASKS["-"])

    assert len(ALL_ADD) == 15 and len(ALL_SUB) == 15
    assert len(HELD_OUT_EQS) == 8 and len(TRAIN_EQS) == 22
    assert set(TRAIN_EQS).isdisjoint(set(HELD_OUT_EQS))
    assert set(TRAIN_EQS) | set(HELD_OUT_EQS) == set(ALL_ADD) | set(ALL_SUB)
    for a, op, b, ans in TRAIN_EQS + HELD_OUT_EQS:
        assert (a + b == ans) if op == "+" else (a - b == ans)
        assert 1 <= a <= 6 and 1 <= b <= 6 and 1 <= ans <= 6


def test_stage4_loader_train_and_eval_cpu():
    """End-to-end CPU smoke test of Stage4Clips (multi-worker), all 3 masks, and Eval 4A/4B/4C."""
    torch.manual_seed(0)
    # Synthetic scene bank with 2 scenes per count 1..6 (with varying fg_area so area-opposed pairs exist)
    bank = {
        n: [
            (np.full((128, 128, 3), 60 + n * 15, dtype=np.uint8), 100 * (7 - n)),
            (np.full((128, 128, 3), 70 + n * 15, dtype=np.uint8), 50 * n),
        ]
        for n in range(1, 7)
    }

    loader = torch.utils.data.DataLoader(Stage4Clips(bank, grounded_frac=0.5, seed=0), batch_size=4, num_workers=2)
    it = iter(loader)
    for _ in range(4):
        b = next(it)
        assert b.shape == (4, 32, 128, 128, 3)

    enc = Encoder(img=128, patch=8, frames=32, tubelet=4, dim=64, depth=1, heads=2)
    pred = Predictor(enc, dim=32, depth=1, heads=2)
    tgt = copy.deepcopy(enc).requires_grad_(False)
    mean = torch.zeros(1, 3, 1, 1, 1)
    std = torch.ones(1, 3, 1, 1, 1)
    ans_mask = answer_token_mask(enc.slots, enc.grid)

    clips = torch.from_numpy(np.stack([render_arithmetic_clip(TRAIN_EQS[i], random.Random(i), bank)[0] for i in range(2)], axis=0))
    seen_kinds = set()
    rng = random.Random(0)
    for _ in range(30):
        kind, ctx_1d, tg_1d = sample_stage4_mask(rng, enc.slots, enc.grid)
        if kind in seen_kinds:
            continue
        seen_kinds.add(kind)
        enc.zero_grad()
        pred.zero_grad()
        loss = stage2_step(enc, tgt, pred, clips, ctx_1d, tg_1d, ans_mask, mean, std, sign_weight=20.0)
        assert torch.isfinite(loss)
        loss.backward()
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in enc.parameters())
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in pred.parameters())
    assert seen_kinds == {"ans_from_prefix", "ans_from_ops", "scene_from_ops"}

    suite = build_stage4_eval_suite(bank, seed=404, seen_per_eq=1, heldout_grounded_per_eq=2, heldout_sym_per_eq=1)
    res = evaluate_stage4(enc, tgt, pred, suite, device=torch.device("cpu"), batch_size=4)
    assert set(res.keys()) == {"eval_4a_seen_sym", "eval_4b_heldout_grounded", "eval_4b_heldout_ops", "eval_4c_heldout_sym"}
    assert res["eval_4b_heldout_grounded"]["area_opposed_decisions"] > 0
