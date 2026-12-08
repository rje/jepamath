"""Unit tests for Stage 3: Written glyphs, zero-object flashcards, native JEPA zero-shot evals, and trainer."""

from __future__ import annotations

import copy
import random

import numpy as np
import torch

from jepatrain.model import Encoder, Predictor
from jepatrain.stage2_data import PANEL_SIZE, render_counting_clip
from jepatrain.stage2_eval import sign_token_indices
from jepatrain.stage2_train import stage2_step
from jepatrain.stage3_data import (
    EXACT_GLYPH_PIXELS,
    GLYPH_MASKS,
    GLYPH_PANELS,
    render_flashcard_clip,
)
from jepatrain.stage3_eval import (
    all_symbol_token_mask,
    evaluate_stage3,
    glyph_token_indices,
)
from jepatrain.stage3_train import FlashcardClips, sample_flashcard_mask


def test_glyphs_area_equalized_and_distinct():
    """All 6 active written glyphs G(1)..G(6) must have exact 72 ink px, identical RGB sum, and distinct shapes."""
    sums = set()
    for k in range(1, 7):
        m = GLYPH_MASKS[k]
        assert m.shape == (PANEL_SIZE, PANEL_SIZE)
        assert int(m.sum()) == EXACT_GLYPH_PIXELS, f"G({k}) has {int(m.sum())} px != {EXACT_GLYPH_PIXELS}"
        sums.add(int(GLYPH_PANELS[k].sum()))
    assert len(sums) == 1, f"Glyph panels have unequal RGB sums: {sums}"
    for i in range(1, 7):
        for j in range(i + 1, 7):
            assert not np.array_equal(GLYPH_MASKS[i], GLYPH_MASKS[j]), f"G({i}) == G({j})"


def test_panel_token_indices_disjoint():
    """Sign panel (top-left) and glyph panel (top-right) must be completely disjoint 9-token sets."""
    for sl in range(8):
        s_idx = set(sign_token_indices(sl, 16).tolist())
        g_idx = set(glyph_token_indices(sl, 16).tolist())
        assert len(s_idx) == 9 and len(g_idx) == 9
        assert s_idx.isdisjoint(g_idx)


def test_flashcard_loader_and_stage3_eval_cpu():
    """End-to-end CPU smoke test of FlashcardClips (multi-worker), flashcard masks, and Eval 3A/3C/3S/2A."""
    torch.manual_seed(0)
    # 1. Verify multi-worker FlashcardClips does not stall
    loader = torch.utils.data.DataLoader(FlashcardClips(seed=0, scrambled=False), batch_size=4, num_workers=2)
    it = iter(loader)
    for _ in range(4):
        b = next(it)
        assert b.shape == (4, 32, 128, 128, 3)

    # 2. Verify all 3 flashcard masks produce finite gradients
    enc = Encoder(img=128, patch=8, frames=32, tubelet=4, dim=64, depth=1, heads=2)
    pred = Predictor(enc, dim=32, depth=1, heads=2)
    tgt = copy.deepcopy(enc).requires_grad_(False)
    mean = torch.zeros(1, 3, 1, 1, 1)
    std = torch.ones(1, 3, 1, 1, 1)
    sym_mask = all_symbol_token_mask(enc.slots, enc.grid)

    clips = torch.from_numpy(np.stack([render_flashcard_clip(k, k, random.Random(k)) for k in (1, 2)], axis=0))
    seen_kinds = set()
    rng = random.Random(0)
    for _ in range(20):
        kind, ctx_1d, tg_1d = sample_flashcard_mask(rng, enc.slots, enc.grid)
        if kind in seen_kinds:
            continue
        seen_kinds.add(kind)
        enc.zero_grad()
        pred.zero_grad()
        loss = stage2_step(enc, tgt, pred, clips, ctx_1d, tg_1d, sym_mask, mean, std, sign_weight=10.0)
        assert torch.isfinite(loss)
        loss.backward()
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in enc.parameters())
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in pred.parameters())
    assert seen_kinds == {"s2g_slot7", "g2s_slot7", "cross_slot"}

    # 3. Verify evaluate_stage3 returns all expected zero-shot metrics
    samples = []
    for n in range(1, 7):
        base = np.full((128, 128, 3), 80 + n * 10, dtype=np.uint8)
        objs = [(i + 1, 35.0 + i * 11.0, 55.0 + (i % 2) * 20.0, 30 * (7 - n)) for i in range(n)]
        fr, meta = render_counting_clip(base, objs, random.Random(n + 20), arm="ordered")
        samples.append((fr, meta))

    res = evaluate_stage3(enc, tgt, pred, samples, device=torch.device("cpu"), batch_size=2)
    expected_keys = {
        "eval_3a_direct",
        "eval_3a_give_n",
        "eval_3c_chained",
        "eval_3c_give_n",
        "eval_3s_flashcard",
        "eval_2a_retention",
        "eval_2c_retention",
    }
    assert set(res.keys()) == expected_keys
    assert res["eval_3c_chained"]["area_opposed_decisions"] > 0
    assert res["eval_3s_flashcard"]["total"] == 60
