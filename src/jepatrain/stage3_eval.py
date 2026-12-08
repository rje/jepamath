"""Stage 3 native JEPA evaluations: Zero-Shot Transitive Transfer (Scene -> Sign -> Glyph).

All evaluations are 100% native JEPA L2 latent prediction-error rankings (zero supervised readout / linear probes):
  - Eval 3A (Direct Zero-Shot Scene -> Glyph): Given only Slot 0 (static 3D scene, S(0) top-left, G(0) top-right),
    predict Slot 7's 3x3 glyph panel (r=0..2, c=13..15) in a single pass and rank G(1)..G(6).
  - Eval 3C (Latent-Chained Zero-Shot Scene -> Sign_hat -> Glyph): Purely in JEPA latent space (never decoding to
    pixels): Step 1 predicts Slot 7's 9 sign tokens z_hat_sign from Slot 0; Step 2 feeds z_hat_sign into pred to
    predict Slot 7's 9 glyph tokens and ranks G(1)..G(6). Reports 6-way acc, area-opposed 2-AFC (60,160 decisions),
    and Zero-Shot Glyph-Give-N (N=1..6).
  - Eval 3S (Flashcard Sanity): On held-out zero-object flashcards, predicts G(k) from S(k) (Slot 7 sign -> glyph).
  - Eval 2A (Stage-2 Retention): Standard Stage-2 static Scene -> S(N) accuracy, area-opposed 2-AFC, and Give-N.
"""

from __future__ import annotations

import random

import numpy as np
import torch
import torch.nn.functional as F

from jepaeval.vjepa import IMAGENET_MEAN, IMAGENET_STD

from .stage2_eval import (
    _amp_ctx,
    _norm_clips,
    compute_static_error_matrix,
    score_eval_a,
    score_eval_c_give_n,
    sign_token_indices,
)
from .stage3_data import render_flashcard_clip, stamp_glyph


def glyph_token_indices(slot: int, grid: int = 16) -> torch.Tensor:
    """Return the 9 token indices for the top-right 3x3 written glyph panel in `slot`."""
    base = slot * grid * grid
    return torch.tensor([base + r * grid + c for r in range(3) for c in range(grid - 3, grid)], dtype=torch.long)


def all_symbol_token_mask(slots: int = 8, grid: int = 16) -> torch.Tensor:
    """Boolean mask [slots * grid * grid] that is True on BOTH the top-left sign panel and top-right glyph panel."""
    m = torch.zeros(slots, grid, grid, dtype=torch.bool)
    m[:, :3, :3] = True
    m[:, :3, grid - 3 :] = True
    return m.flatten()


def _make_static_glyph_candidates(slot0_frames: np.ndarray) -> np.ndarray:
    """Build 6 leak-free static clips [6, 32, 128, 128, 3] from Slot 0 frames [4, 128, 128, 3].

    Slots 0..6 hold static Slot 0 frames with neutral S(0) top-left and neutral G(0) top-right (zero counting cues,
    zero hand signs). Slot 7 holds the same static frame with neutral S(0) top-left and candidate glyph G(c) top-right.
    """
    base = np.tile(slot0_frames, (8, 1, 1, 1))
    for f in range(32):
        stamp_glyph(base[f], 0)
    cands = np.repeat(base[None], 6, axis=0)
    for c in range(1, 7):
        for f in range(28, 32):
            stamp_glyph(cands[c - 1, f], c)
    return cands


@torch.no_grad()
def compute_glyph_error_matrices(
    enc,
    tgt,
    pred,
    samples: list[tuple[np.ndarray, dict]],
    device: torch.device,
    batch_size: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute [M, 6] L2 error matrices for BOTH Direct (3A) and Latent-Chained (3C) zero-shot Scene -> Glyph."""
    enc.eval()
    tgt.eval()
    pred.eval()
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1, 1)

    grid = enc.grid
    ctx_slot0 = torch.arange(grid * grid, device=device, dtype=torch.long)
    tg_sign = sign_token_indices(7, grid).to(device)
    tg_glyph = glyph_token_indices(7, grid).to(device)

    M = len(samples)
    err_direct = np.zeros((M, 6), dtype=np.float32)
    err_chained = np.zeros((M, 6), dtype=np.float32)

    for start in range(0, M, batch_size):
        chunk = samples[start : start + batch_size]
        B = len(chunk)
        cands_np = np.stack([_make_static_glyph_candidates(fr[:4]) for fr, _ in chunk], axis=0)

        x0 = _norm_clips(torch.from_numpy(cands_np[:, 0]).to(device), mean, std)
        ctx = ctx_slot0.unsqueeze(0).expand(B, -1)
        ts = tg_sign.unsqueeze(0).expand(B, -1)
        tg = tg_glyph.unsqueeze(0).expand(B, -1)

        with _amp_ctx(device):
            z0 = enc(x0, keep=ctx)
            # Direct zero-shot: Slot 0 -> Slot 7 glyph panel
            p_direct = pred(z0, ctx, tg).float()
            # Latent-chained zero-shot: Slot 0 -> z_hat_sign (Slot 7 sign) -> Slot 7 glyph panel (pure latent space!)
            z_hat_sign = pred(z0, ctx, ts)
            p_chained = pred(z_hat_sign, ts, tg).float()

        for c in range(6):
            xc = _norm_clips(torch.from_numpy(cands_np[:, c]).to(device), mean, std)
            with _amp_ctx(device):
                h = tgt(xc).float()
                h = F.layer_norm(h, (h.size(-1),))
            ht = torch.gather(h, 1, tg[..., None].expand(-1, -1, h.shape[-1]))
            err_direct[start : start + B, c] = (p_direct - ht).pow(2).mean(dim=(1, 2)).cpu().numpy()
            err_chained[start : start + B, c] = (p_chained - ht).pow(2).mean(dim=(1, 2)).cpu().numpy()

    return err_direct, err_chained


@torch.no_grad()
def eval_flashcard_sanity(
    enc,
    tgt,
    pred,
    device: torch.device,
    per_k: int = 10,
    seed: int = 777,
) -> dict:
    """Eval 3S: Symbol-to-symbol flashcard sanity check S(k) -> G(k) on held-out zero-object flashcards."""
    enc.eval()
    tgt.eval()
    pred.eval()
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1, 1)

    grid = enc.grid
    ts_1d = sign_token_indices(7, grid).to(device)
    tg_1d = glyph_token_indices(7, grid).to(device)
    rng = random.Random(seed)

    clips = []
    labels = []
    for k in range(1, 7):
        for _ in range(per_k):
            clips.append(render_flashcard_clip(k, k, rng, layout="joint"))
            labels.append(k)
    arr = np.stack(clips, axis=0)  # [B, 32, 128, 128, 3]
    B = arr.shape[0]
    ts = ts_1d.unsqueeze(0).expand(B, -1)
    tg = tg_1d.unsqueeze(0).expand(B, -1)

    x_ctx = _norm_clips(torch.from_numpy(arr).to(device), mean, std)
    with _amp_ctx(device):
        z_sign = enc(x_ctx, keep=ts)
        p_glyph = pred(z_sign, ts, tg).float()

    errs = np.zeros((B, 6), dtype=np.float32)
    for c in range(1, 7):
        cand = arr.copy()
        for b in range(B):
            for f in range(28, 32):
                stamp_glyph(cand[b, f], c)
        xc = _norm_clips(torch.from_numpy(cand).to(device), mean, std)
        with _amp_ctx(device):
            h = tgt(xc).float()
            h = F.layer_norm(h, (h.size(-1),))
        ht = torch.gather(h, 1, tg[..., None].expand(-1, -1, h.shape[-1]))
        errs[:, c - 1] = (p_glyph - ht).pow(2).mean(dim=(1, 2)).cpu().numpy()

    preds = errs.argmin(axis=1) + 1
    labels_arr = np.array(labels)
    acc = round(float((preds == labels_arr).mean() * 100.0), 2)
    per_n = {str(k): round(float((preds[labels_arr == k] == k).mean() * 100.0), 2) for k in range(1, 7)}
    return {"acc": acc, "per_n": per_n, "total": B}


def evaluate_stage3(
    enc,
    tgt,
    pred,
    eval_samples: list[tuple[np.ndarray, dict]],
    device: torch.device,
    batch_size: int = 32,
) -> dict:
    """Run all Stage-3 native JEPA evaluations: 3A (direct), 3C (latent-chained), 3S (flashcards), 2A (retention)."""
    metas = [m for _, m in eval_samples]
    err_direct, err_chained = compute_glyph_error_matrices(enc, tgt, pred, eval_samples, device=device, batch_size=batch_size)
    eval_3a = score_eval_a(err_direct, metas)
    eval_3a_given = score_eval_c_give_n(err_direct, metas)
    eval_3c = score_eval_a(err_chained, metas)
    eval_3c_given = score_eval_c_give_n(err_chained, metas)
    eval_3s = eval_flashcard_sanity(enc, tgt, pred, device=device)

    err_s2 = compute_static_error_matrix(enc, tgt, pred, eval_samples, device=device, batch_size=batch_size)
    eval_2a = score_eval_a(err_s2, metas)
    eval_2c = score_eval_c_give_n(err_s2, metas)

    return {
        "eval_3a_direct": eval_3a,
        "eval_3a_give_n": eval_3a_given,
        "eval_3c_chained": eval_3c,
        "eval_3c_give_n": eval_3c_given,
        "eval_3s_flashcard": eval_3s,
        "eval_2a_retention": eval_2a,
        "eval_2c_retention": eval_2c,
    }
