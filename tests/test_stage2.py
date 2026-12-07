"""Unit tests for Stage 2: Visual Counting Routine data generator, native JEPA evals, and trainer."""

from __future__ import annotations

import copy
import random

import numpy as np
import torch

from jepatrain.model import Encoder, Predictor
from jepatrain.stage2_data import (
    EXACT_SIGN_PIXELS,
    PANEL_SIZE,
    SIGN_MASKS,
    SIGN_PANELS,
    render_counting_clip,
)
from jepatrain.stage2_eval import (
    all_sign_token_mask,
    evaluate_stage2,
    sign_token_indices,
)
from jepatrain.stage2_train import sample_stage2_mask, stage2_step


def test_signs_area_equalized_and_distinct():
    """All 6 active visual signs S(1)..S(6) must have identical foreground area (80 px) and distinct patterns."""
    seen = []
    for k in range(1, 7):
        m = SIGN_MASKS[k]
        assert m.shape == (PANEL_SIZE, PANEL_SIZE)
        assert int(m.sum()) == EXACT_SIGN_PIXELS, f"S({k}) has {int(m.sum())} px != {EXACT_SIGN_PIXELS}"
        # Total RGB sum of every active sign panel must be identical (zero brightness/area shortcut)
        panel_sum = int(SIGN_PANELS[k].sum())
        seen.append((k, panel_sum, m))
    sums = {s for _, s, _ in seen}
    assert len(sums) == 1, f"Active sign panels have unequal pixel sums: {sums}"
    for i in range(len(seen)):
        for j in range(i + 1, len(seen)):
            assert not np.array_equal(seen[i][2], seen[j][2]), f"S({seen[i][0]}) == S({seen[j][0]})"


def test_ordered_vs_scrambled_matched():
    """Matched ordered and scrambled clips share identical visiting order, timing, Slot 0, and Slot 7."""
    base = np.full((128, 128, 3), 100, dtype=np.uint8)
    objs = [(1, 40.0, 50.0, 40), (2, 60.0, 70.0, 50), (3, 80.0, 60.0, 35), (4, 50.0, 90.0, 45)]
    fr_ord, m_ord = render_counting_clip(base, objs, random.Random(123), arm="ordered")
    fr_scr, m_scr = render_counting_clip(base, objs, random.Random(123), arm="scrambled")

    assert fr_ord.shape == (32, 128, 128, 3)
    assert m_ord["n"] == m_scr["n"] == 4
    assert m_ord["visit_ids"] == m_scr["visit_ids"]
    assert m_ord["active_slots"] == m_scr["active_slots"]
    assert m_ord["step_signs"] == [1, 2, 3, 4]
    assert m_scr["step_signs"][-1] == 4
    assert len(set(m_scr["step_signs"])) == 4
    # Slot 0 and Slot 7 must be pixel-identical across arms
    assert np.array_equal(fr_ord[:4], fr_scr[:4])
    assert np.array_equal(fr_ord[28:], fr_scr[28:])
    # Outside the 24x24 signing panel, ALL 32 frames must be pixel-identical across arms
    mask_outside = np.ones((128, 128), dtype=bool)
    mask_outside[:PANEL_SIZE, :PANEL_SIZE] = False
    assert np.array_equal(fr_ord[:, mask_outside], fr_scr[:, mask_outside])


def test_stage2_eval_and_train_step_cpu():
    """End-to-end CPU smoke test of Stage-2 JEPA forward/backward step and Eval A/B/C."""
    torch.manual_seed(0)
    enc = Encoder(img=128, patch=8, frames=32, tubelet=4, dim=64, depth=1, heads=2)
    pred = Predictor(enc, dim=32, depth=1, heads=2)
    tgt = copy.deepcopy(enc).requires_grad_(False)

    # Build 6 synthetic clips (N = 1..6)
    samples = []
    for n in range(1, 7):
        base = np.full((128, 128, 3), 80 + n * 10, dtype=np.uint8)
        objs = [(i + 1, 35.0 + i * 12.0, 50.0 + (i % 2) * 20.0, 30 * (7 - n)) for i in range(n)]
        fr, meta = render_counting_clip(base, objs, random.Random(n + 10), arm="ordered")
        samples.append((fr, meta))

    # 1. Verify all three mask types produce valid finite gradients
    mean = torch.zeros(1, 3, 1, 1, 1)
    std = torch.ones(1, 3, 1, 1, 1)
    sign_mask_all = all_sign_token_mask(enc.slots, enc.grid)
    clips = torch.from_numpy(np.stack([fr for fr, _ in samples[:2]], axis=0))

    for p_card, p_step, expected in [(1.0, 0.0, "cardinal"), (0.0, 1.0, "step"), (0.0, 0.0, "prefix")]:
        kind, ctx_1d, tg_1d = sample_stage2_mask(random.Random(42), enc.slots, enc.grid, p_cardinal=p_card, p_step=p_step)
        assert kind == expected
        enc.zero_grad()
        pred.zero_grad()
        loss = stage2_step(enc, tgt, pred, clips, ctx_1d, tg_1d, sign_mask_all, mean, std, sign_weight=10.0)
        assert torch.isfinite(loss)
        loss.backward()
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in enc.parameters())
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in pred.parameters())

    # 2. Verify Eval A, Eval B, Eval C run cleanly and return expected keys
    res = evaluate_stage2(enc, tgt, pred, samples, device=torch.device("cpu"), batch_size=2)
    assert set(res.keys()) == {"eval_a", "eval_b", "eval_c"}
    assert 0.0 <= res["eval_a"]["acc"] <= 100.0
    assert res["eval_a"]["area_opposed_decisions"] > 0
    assert 0.0 <= res["eval_a"]["area_opposed_acc"] <= 100.0
    assert res["eval_b"]["total"] == 5  # N = 2..6
    assert 0.0 <= res["eval_b"]["acc"] <= 100.0
    assert res["eval_c"]["n_trials"] == 1
    assert set(res["eval_c"]["per_n"].keys()) == {"1", "2", "3", "4", "5", "6"}
    assert len(sign_token_indices(7, 16)) == 9
