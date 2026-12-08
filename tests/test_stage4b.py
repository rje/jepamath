"""Unit tests for Stage 4B: Iterative latent-space 'counting on' (±1 transitions + multi-hop rollout)."""

from __future__ import annotations

import copy
import random

import numpy as np
import torch

from jepatrain.model import Encoder, Predictor
from jepatrain.stage2_data import render_counting_clip
from jepatrain.stage2_eval import sign_token_indices
from jepatrain.stage3_eval import glyph_token_indices
from jepatrain.stage4b_iter import evaluate_stage4b, op_token_indices, render_step_pair
from jepatrain.stage4b_train import STEP_TRANSITIONS, StepClips, latent_transition_step


def test_step_transitions_and_disjoint_tokens():
    """Only elementary ±1 transitions exist (10 total); sign, op, and glyph token panels are disjoint."""
    assert len(STEP_TRANSITIONS) == 10
    for sl in range(8):
        s_set = set(sign_token_indices(sl, 16).tolist())
        o_set = set(op_token_indices(sl, 16).tolist())
        g_set = set(glyph_token_indices(sl, 16).tolist())
        assert len(s_set) == len(o_set) == len(g_set) == 9
        assert s_set.isdisjoint(o_set) and s_set.isdisjoint(g_set) and o_set.isdisjoint(g_set)


def test_stage4b_train_and_eval_cpu():
    """End-to-end CPU smoke test of StepClips, latent_transition_step, and evaluate_stage4b."""
    torch.manual_seed(0)
    loader = torch.utils.data.DataLoader(StepClips(seed=0), batch_size=4, num_workers=2)
    it = iter(loader)
    for _ in range(3):
        b_cur, b_next = next(it)
        assert b_cur.shape == b_next.shape == (4, 32, 128, 128, 3)

    enc = Encoder(img=128, patch=8, frames=32, tubelet=4, dim=64, depth=1, heads=2)
    pred = Predictor(enc, dim=32, depth=1, heads=2)
    tgt = copy.deepcopy(enc).requires_grad_(False)
    mean = torch.zeros(1, 3, 1, 1, 1)
    std = torch.ones(1, 3, 1, 1, 1)

    p1 = render_step_pair(2, "+", random.Random(0))
    p2 = render_step_pair(5, "-", random.Random(1))
    clips_cur = torch.from_numpy(np.stack([p1[0], p2[0]], axis=0))
    clips_next = torch.from_numpy(np.stack([p1[1], p2[1]], axis=0))
    ctx_1d = torch.cat([sign_token_indices(7, 16), op_token_indices(7, 16)], dim=0)
    tg_1d = sign_token_indices(7, 16)
    pred.zero_grad()
    loss = latent_transition_step(tgt, pred, clips_cur, clips_next, ctx_1d, tg_1d, mean, std, noise_std=0.05)
    assert torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in pred.parameters())

    samples = []
    for n in range(1, 7):
        base = np.full((128, 128, 3), 80 + n * 10, dtype=np.uint8)
        objs = [(i + 1, 35.0 + i * 11.0, 55.0 + (i % 2) * 20.0, 30 * (7 - n)) for i in range(n)]
        fr, meta = render_counting_clip(base, objs, random.Random(n + 30), arm="ordered")
        samples.append((fr, meta))

    res = evaluate_stage4b(enc, tgt, pred, samples, device=torch.device("cpu"), batch_size=2)
    assert set(res.keys()) == {"eval_4b_sym", "eval_4b_grounded", "eval_2a_retention", "eval_2c_retention"}
    assert set(res["eval_4b_sym"]["by_hops_sign"].keys()) == {"1", "2", "3", "4", "5"}
    assert res["eval_4b_grounded"]["area_opposed_decisions"] > 0
