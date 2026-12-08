"""Stage 4B: Elementary ±1 transition clip generator and iterative latent-space 'counting on' evaluator.

Trains ONLY single-step (+1 / -1) transitions (never any multi-step sum b >= 2), then evaluates zero-shot
compositional generalization across all 30 equations (20 unseen multi-step equations with b in 2..5) both:
  - Eval 4B-Sym: Pure symbolic iterative latent rollout starting from S(a), iterating pred b times.
  - Eval 4B-Grounded: End-to-end 3D visual arithmetic (Scene A ± Scene B on held-out v4b_probe scenes,
    starting from predicted latent z_hat_0 = pred(enc(Scene A)) and rolling out b_hat times purely in latent space).
"""

from __future__ import annotations

import random
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

from jepaeval.vjepa import IMAGENET_MEAN, IMAGENET_STD

from .stage2_data import PANEL_SIZE, stamp_sign
from .stage2_eval import (
    _amp_ctx,
    _norm_clips,
    compute_static_error_matrix,
    score_eval_a,
    score_eval_c_give_n,
    sign_token_indices,
)
from .stage3_data import stamp_glyph
from .stage3_eval import glyph_token_indices
from .stage4_data import ALL_ADD, ALL_SUB, HELD_OUT_EQS, OP_PANELS, make_neutral_bg

ALL_EQS = ALL_ADD + ALL_SUB
HELD_OUT_SET = set(HELD_OUT_EQS)


def op_token_indices(slot: int, grid: int = 16) -> torch.Tensor:
    """Return the 9 token indices for the operator panel (y=0..24, x=32..56 -> r=0..2, c=4..6) in `slot`."""
    base = slot * grid * grid
    return torch.tensor([base + r * grid + c for r in range(3) for c in range(4, 7)], dtype=torch.long)


def stamp_step_frame(frame: np.ndarray, sign_id: int, op: str, glyph_id: int) -> None:
    """Stamp top-left S(sign_id), top-center-left op ('+'/'-'), and top-right G(glyph_id)."""
    stamp_sign(frame, sign_id)
    frame[:PANEL_SIZE, 32:56] = OP_PANELS[op]
    stamp_glyph(frame, glyph_id)


def render_step_pair(k: int, op: str, rng: random.Random) -> tuple[np.ndarray, np.ndarray]:
    """Render a matched pair of 32x128x128x3 zero-object clips for same-slot (Slot 7 -> Slot 7) ±1 training.

    clip_cur  : all frames show (S(k), op, G(k))       -> Slot 7 holds S(k) and op
    clip_next : all frames show (S(k±1), op, G(k±1))   -> Slot 7 holds S(k±1) and G(k±1)
    """
    k_next = k + 1 if op == "+" else k - 1
    if not (1 <= k <= 6 and 1 <= k_next <= 6):
        raise ValueError(f"invalid ±1 transition: k={k}, op={op!r}")
    bg = make_neutral_bg(rng)
    f_a = bg.copy()
    stamp_step_frame(f_a, k, op, k)
    f_b = bg.copy()
    stamp_step_frame(f_b, k_next, op, k_next)
    return np.repeat(f_a[None], 32, axis=0), np.repeat(f_b[None], 32, axis=0)


def render_step_clip(k: int, op: str, rng: random.Random) -> np.ndarray:
    """Render a 32x128x128x3 zero-object elementary ±1 transition clip.

    Slots 0..3: (S(k), op, G(k))
    Slots 4..7: (S(k ± 1), op, G(k ± 1))
    """
    k_next = k + 1 if op == "+" else k - 1
    if not (1 <= k <= 6 and 1 <= k_next <= 6):
        raise ValueError(f"invalid ±1 transition: k={k}, op={op!r}")
    bg = make_neutral_bg(rng)
    f_a = bg.copy()
    stamp_step_frame(f_a, k, op, k)
    f_b = bg.copy()
    stamp_step_frame(f_b, k_next, op, k_next)
    frames = np.empty((32, 128, 128, 3), dtype=np.uint8)
    frames[:16] = f_a[None]
    frames[16:] = f_b[None]
    return frames


@torch.no_grad()
def _compute_symbol_prototypes(enc, tgt, device: torch.device, n_avg: int = 8, seed: int = 999) -> dict:
    """Compute clean layer-normed tgt latent prototypes for S(1..6), G(1..6), and op ('+', '-')."""
    tgt.eval()
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1, 1)
    grid = enc.grid
    s7_idx = sign_token_indices(7, grid).to(device)
    op7_idx = op_token_indices(7, grid).to(device)
    g7_idx = glyph_token_indices(7, grid).to(device)
    rng = random.Random(seed)

    sign_s7 = {}
    glyph_g7 = {}
    op_s7 = {"+": [], "-": []}

    for k in range(1, 7):
        s7_list, g7_list = [], []
        for i in range(n_avg):
            op = "+" if i % 2 == 0 else "-"
            bg = make_neutral_bg(rng)
            fr = bg.copy()
            stamp_step_frame(fr, k, op, k)
            clip = np.repeat(fr[None], 32, axis=0)
            x = _norm_clips(torch.from_numpy(clip[None]).to(device), mean, std)
            with _amp_ctx(device):
                h = tgt(x).float()
                h = F.layer_norm(h, (h.size(-1),))
            s7_list.append(h[0, s7_idx])
            g7_list.append(h[0, g7_idx])
            op_s7[op].append(h[0, op7_idx])
        sign_s7[k] = torch.stack(s7_list).mean(0)   # [9, D]
        glyph_g7[k] = torch.stack(g7_list).mean(0)  # [9, D]

    return {
        "sign_s7": torch.stack([sign_s7[k] for k in range(1, 7)], dim=0),     # [6, 9, D]
        "glyph_g7": torch.stack([glyph_g7[k] for k in range(1, 7)], dim=0),   # [6, 9, D]
        "op_s7": {op: torch.stack(v).mean(0) for op, v in op_s7.items()},     # [9, D] each
    }


@torch.no_grad()
def _iterative_rollout(
    pred,
    z_start: torch.Tensor,
    op_tok: torch.Tensor,
    steps: int,
    ctx_idx: torch.Tensor,
    tg_idx: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Roll out pred iteratively `steps` times purely in JEPA latent space (never decoding to pixels).

    z_start: [B, 9, D] latent sign tokens; op_tok: [B, 9, D] operator tokens.
    At each step t, concatenates [z_cur, op_tok] at ctx_idx = [slot3_sign, slot3_op] and predicts slot7_sign.
    """
    z_cur = z_start
    B = z_cur.shape[0]
    ctx = ctx_idx.unsqueeze(0).expand(B, -1)
    tg = tg_idx.unsqueeze(0).expand(B, -1)
    for _ in range(steps):
        z_in = torch.cat([z_cur, op_tok], dim=1)
        with _amp_ctx(device):
            z_cur = pred(z_in, ctx, tg).float()
        z_cur = F.layer_norm(z_cur, (z_cur.size(-1),))
    return z_cur


@torch.no_grad()
def eval_iterative_symbolic(enc, tgt, pred, protos: dict, device: torch.device) -> dict:
    """Eval 4B-Sym: Pure symbolic zero-shot iterative arithmetic across ALL 30 equations (b = 1..5)."""
    pred.eval()
    grid = enc.grid
    s7_idx = sign_token_indices(7, grid).to(device)
    op7_idx = op_token_indices(7, grid).to(device)
    ctx_idx = torch.cat([s7_idx, op7_idx], dim=0)
    g7_idx = glyph_token_indices(7, grid).to(device)

    sign_s7 = protos["sign_s7"]    # [6, 9, D]
    glyph_g7 = protos["glyph_g7"]  # [6, 9, D]

    by_hops_sign: dict[int, list[int]] = defaultdict(list)
    by_hops_glyph: dict[int, list[int]] = defaultdict(list)
    held8_sign, held8_glyph = [], []
    per_eq = {}

    for a, op, b, ans in ALL_EQS:
        z0 = sign_s7[a - 1 : a]  # [1, 9, D]
        op_tok = protos["op_s7"][op].unsqueeze(0)  # [1, 9, D]
        z_final = _iterative_rollout(pred, z0, op_tok, b, ctx_idx, s7_idx, device)  # [1, 9, D]

        # Score against S(1)..S(6) prototypes
        err_s = (z_final - sign_s7).pow(2).mean(dim=(1, 2))  # [6]
        pred_s = int(err_s.argmin().item()) + 1
        hit_s = int(pred_s == ans)

        # Also chain 1 final hop to written glyph G(1)..G(6)
        with _amp_ctx(device):
            p_g = pred(z_final, s7_idx.unsqueeze(0), g7_idx.unsqueeze(0)).float()
        err_g = (p_g - glyph_g7).pow(2).mean(dim=(1, 2))
        pred_g = int(err_g.argmin().item()) + 1
        hit_g = int(pred_g == ans)

        by_hops_sign[b].append(hit_s)
        by_hops_glyph[b].append(hit_g)
        if (a, op, b, ans) in HELD_OUT_SET:
            held8_sign.append(hit_s)
            held8_glyph.append(hit_g)
        per_eq[f"{a}{op}{b}={ans}"] = {"pred_s": pred_s, "pred_g": pred_g, "ok_s": bool(hit_s), "ok_g": bool(hit_g)}

    all_s = [h for v in by_hops_sign.values() for h in v]
    zs_s = [h for k, v in by_hops_sign.items() if k >= 2 for h in v]
    zs_g = [h for k, v in by_hops_glyph.items() if k >= 2 for h in v]
    return {
        "all30_sign_acc": round(100.0 * float(np.mean(all_s)), 2),
        "zeroshot_bge2_sign_acc": round(100.0 * float(np.mean(zs_s)), 2),
        "zeroshot_bge2_glyph_acc": round(100.0 * float(np.mean(zs_g)), 2),
        "stage4_held8_sign_acc": round(100.0 * float(np.mean(held8_sign)), 2),
        "stage4_held8_glyph_acc": round(100.0 * float(np.mean(held8_glyph)), 2),
        "by_hops_sign": {str(k): round(100.0 * float(np.mean(v)), 1) for k, v in sorted(by_hops_sign.items())},
        "by_hops_glyph": {str(k): round(100.0 * float(np.mean(v)), 1) for k, v in sorted(by_hops_glyph.items())},
    }


@torch.no_grad()
def eval_iterative_grounded(
    enc,
    tgt,
    pred,
    eval_samples: list[tuple[np.ndarray, dict]],
    protos: dict,
    device: torch.device,
    trials_per_eq: int = 10,
    seed: int = 404,
) -> dict:
    """Eval 4B-Grounded: End-to-end 3D visual arithmetic (Scene A ± Scene B -> S(ans) & G(ans)) on v4b_probe!

    NO symbolic operands a or b are given in pixels:
      1. Perceive Scene A -> z_hat_0 = pred(enc(Scene A), slot0, slot7_sign) (purely in latent space!)
      2. Perceive Scene B -> native JEPA count estimate b_hat = argmin_c err(Scene B, S(c))
      3. Roll out pred iteratively b_hat times purely in latent space starting from z_hat_0 -> z_final
      4. Score z_final against S(1)..S(6) (and via 1 final hop against G(1)..G(6)).
    """
    enc.eval()
    tgt.eval()
    pred.eval()
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1, 1)
    grid = enc.grid
    ctx_slot0 = torch.arange(grid * grid, device=device, dtype=torch.long)
    s7_idx = sign_token_indices(7, grid).to(device)
    op7_idx = op_token_indices(7, grid).to(device)
    ctx_step = torch.cat([s7_idx, op7_idx], dim=0)
    g7_idx = glyph_token_indices(7, grid).to(device)

    # Precompute Stage-2 static z_hat_sign [M, 9, D] and predicted count b_hat [M] for all 600 v4b_probe scenes
    M = len(eval_samples)
    z_hat_all = torch.zeros((M, 9, enc.dim), device=device, dtype=torch.float32)
    b_hat_all = np.zeros(M, dtype=np.int64)
    sign_s7 = protos["sign_s7"]
    glyph_g7 = protos["glyph_g7"]

    for start in range(0, M, 32):
        chunk = eval_samples[start : start + 32]
        B = len(chunk)
        # Leak-free static Slot 0 tiled across 32 frames
        arr = np.stack([np.tile(fr[:4], (8, 1, 1, 1)) for fr, _ in chunk], axis=0)
        x = _norm_clips(torch.from_numpy(arr).to(device), mean, std)
        ctx = ctx_slot0.unsqueeze(0).expand(B, -1)
        tg = s7_idx.unsqueeze(0).expand(B, -1)
        with _amp_ctx(device):
            z0 = enc(x, keep=ctx)
            p_s = pred(z0, ctx, tg).float()
        p_s_norm = F.layer_norm(p_s, (p_s.size(-1),))
        z_hat_all[start : start + B] = p_s_norm
        # Native JEPA count estimate for Scene B using L2 distance to S(1)..S(6) prototypes
        d = (p_s_norm[:, None, :, :] - sign_s7[None, :, :, :]).pow(2).mean(dim=(2, 3))  # [B, 6]
        b_hat_all[start : start + B] = d.argmin(dim=1).cpu().numpy() + 1

    by_n: dict[int, list[int]] = defaultdict(list)
    for idx, (_, meta) in enumerate(eval_samples):
        by_n[int(meta["n"])].append(idx)

    rng = random.Random(seed)
    all_hits_s, zs_hits_s, zs_hits_g, held8_hits_s = [], [], [], []
    zs_errs_s, zs_ans, zs_areas = [], [], []

    for a, op, b, ans in ALL_EQS:
        op_tok = protos["op_s7"][op].unsqueeze(0)
        for _ in range(trials_per_eq):
            ia = rng.choice(by_n[a])
            ib = rng.choice(by_n[b])
            z_start = z_hat_all[ia : ia + 1]
            b_hat = int(b_hat_all[ib])
            z_final = _iterative_rollout(pred, z_start, op_tok, b_hat, ctx_step, s7_idx, device)

            err_s = (z_final - sign_s7).pow(2).mean(dim=(1, 2))  # [6]
            pred_s = int(err_s.argmin().item()) + 1
            hit_s = int(pred_s == ans)

            with _amp_ctx(device):
                p_g = pred(z_final, s7_idx.unsqueeze(0), g7_idx.unsqueeze(0)).float()
            err_g = (p_g - glyph_g7).pow(2).mean(dim=(1, 2))
            pred_g = int(err_g.argmin().item()) + 1
            hit_g = int(pred_g == ans)

            all_hits_s.append(hit_s)
            if (a, op, b, ans) in HELD_OUT_SET:
                held8_hits_s.append(hit_s)
            if b >= 2:
                zs_hits_s.append(hit_s)
                zs_hits_g.append(hit_g)
                zs_errs_s.append(err_s.cpu().numpy())
                zs_ans.append(ans)
                # Total visual area of the two input scenes
                area_sum = eval_samples[ia][1]["fg_area"] + eval_samples[ib][1]["fg_area"]
                zs_areas.append(area_sum)

    # Area-opposed 2-AFC on zero-shot b >= 2 grounded 3D arithmetic trials
    zs_errs_arr = np.stack(zs_errs_s, axis=0)
    zs_ans_arr = np.array(zs_ans)
    zs_area_arr = np.array(zs_areas)
    opp_ok, opp_tot = 0, 0
    K = len(zs_ans_arr)
    for i in range(K):
        for j in range(K):
            if zs_ans_arr[i] > zs_ans_arr[j] and zs_area_arr[i] < zs_area_arr[j]:
                opp_ok += int(zs_errs_arr[i, zs_ans_arr[i] - 1] < zs_errs_arr[i, zs_ans_arr[j] - 1])
                opp_ok += int(zs_errs_arr[j, zs_ans_arr[j] - 1] < zs_errs_arr[j, zs_ans_arr[i] - 1])
                opp_tot += 2

    return {
        "all30_sign_acc": round(100.0 * float(np.mean(all_hits_s)), 2),
        "zeroshot_bge2_sign_acc": round(100.0 * float(np.mean(zs_hits_s)), 2),
        "zeroshot_bge2_glyph_acc": round(100.0 * float(np.mean(zs_hits_g)), 2),
        "stage4_held8_sign_acc": round(100.0 * float(np.mean(held8_hits_s)), 2),
        "area_opposed_acc": round(100.0 * opp_ok / opp_tot, 2) if opp_tot > 0 else None,
        "area_opposed_decisions": opp_tot,
    }


def evaluate_stage4b(
    enc,
    tgt,
    pred,
    eval_samples: list[tuple[np.ndarray, dict]],
    device: torch.device,
    batch_size: int = 32,
) -> dict:
    """Run all Stage-4B evaluations: 4B-Sym, 4B-Grounded, and Stage-2 retention."""
    protos = _compute_symbol_prototypes(enc, tgt, device=device)
    e_sym = eval_iterative_symbolic(enc, tgt, pred, protos, device=device)
    e_grd = eval_iterative_grounded(enc, tgt, pred, eval_samples, protos, device=device)
    metas = [m for _, m in eval_samples]
    err_s2 = compute_static_error_matrix(enc, tgt, pred, eval_samples, device=device, batch_size=batch_size)
    e_2a = score_eval_a(err_s2, metas)
    e_2c = score_eval_c_give_n(err_s2, metas)
    return {
        "eval_4b_sym": e_sym,
        "eval_4b_grounded": e_grd,
        "eval_2a_retention": e_2a,
        "eval_2c_retention": e_2c,
    }
