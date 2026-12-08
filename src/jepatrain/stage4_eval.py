"""Stage 4 native JEPA evaluations: Grounded & Pure-Symbolic Arithmetic with Held-Out Generalization.

All evaluations are 100% native JEPA L2 latent prediction-error rankings on Slot 7's 9 answer-glyph tokens
(top-right 3x3 panel, r=0..2, c=13..15; zero supervised readout / linear probes; chance = 16.7% 6-way):
  - Eval 4A (Seen Symbolic): Pure symbolic (zero-object) accuracy on the 22 training equations.
  - Eval 4B-full (Held-Out Grounded, Slots 0..5 -> Slot 7): On the 8 held-out equations with disjoint v4b_probe
    3D scenes (including area-opposed 2-AFC where ans_high > ans_low and fg_area_high < fg_area_low, chance 50%).
  - Eval 4B-operands (Held-Out Grounded, Slots 0..3 -> Slot 7): Sees ONLY scene(a) and scene(b) + G(a) op G(b)
    (NEVER sees scene(ans)!), testing genuine visual+symbolic arithmetic composition on held-out equations.
  - Eval 4C (Held-Out Pure Symbolic): On the 8 held-out equations with ZERO 3D objects in pixels, testing pure
    symbolic generalization (commutativity: 2+3, 4+2; novel symmetric: 2+2, 3+3; and 4 held-out subtractions).
"""

from __future__ import annotations

import random
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

from jepaeval.vjepa import IMAGENET_MEAN, IMAGENET_STD

from .stage2_eval import _amp_ctx, _norm_clips
from .stage3_data import stamp_glyph
from .stage3_eval import glyph_token_indices
from .stage4_data import HELD_OUT_EQS, TRAIN_EQS, render_arithmetic_clip


@torch.no_grad()
def _score_arithmetic_clips(
    enc,
    tgt,
    pred,
    clips_and_metas: list[tuple[np.ndarray, dict]],
    ctx_slots: int,
    device: torch.device,
    batch_size: int = 32,
) -> tuple[np.ndarray, dict]:
    """Compute [M, 6] L2 error matrix on Slot 7's 9 answer-glyph tokens given Slots 0..ctx_slots-1 context.

    Slot 6's answer panel is neutralized to G(0) before target encoding so tgt cannot leak the true answer from Slot 6.
    """
    enc.eval()
    tgt.eval()
    pred.eval()
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1, 1)

    grid = enc.grid
    tps = grid * grid
    ctx_1d = torch.arange(ctx_slots * tps, device=device, dtype=torch.long)
    tg_1d = glyph_token_indices(7, grid).to(device)

    M = len(clips_and_metas)
    errors = np.zeros((M, 6), dtype=np.float32)

    for start in range(0, M, batch_size):
        chunk = clips_and_metas[start : start + batch_size]
        B = len(chunk)
        base_arr = np.stack([fr.copy() for fr, _ in chunk], axis=0)  # [B, 32, 128, 128, 3]
        # Neutralize Slot 6 & Slot 7 answer panel to G(0) so neither enc nor tgt can leak true answer from Slot 6
        for b in range(B):
            for f in range(24, 32):
                stamp_glyph(base_arr[b, f], 0)

        x0 = _norm_clips(torch.from_numpy(base_arr).to(device), mean, std)
        ctx = ctx_1d.unsqueeze(0).expand(B, -1)
        tg = tg_1d.unsqueeze(0).expand(B, -1)
        with _amp_ctx(device):
            z = enc(x0, keep=ctx)
            p = pred(z, ctx, tg).float()  # [B, 9, D]

        for c in range(1, 7):
            cand = base_arr.copy()
            for b in range(B):
                for f in range(28, 32):
                    stamp_glyph(cand[b, f], c)
            xc = _norm_clips(torch.from_numpy(cand).to(device), mean, std)
            with _amp_ctx(device):
                h = tgt(xc).float()
                h = F.layer_norm(h, (h.size(-1),))
            ht = torch.gather(h, 1, tg[..., None].expand(-1, -1, h.shape[-1]))
            errors[start : start + B, c - 1] = (p - ht).pow(2).mean(dim=(1, 2)).cpu().numpy()

    metas = [m for _, m in clips_and_metas]
    ans = np.array([m["ans"] for m in metas], dtype=np.int64)
    preds = errors.argmin(axis=1) + 1
    acc = round(float((preds == ans).mean() * 100.0), 2)

    per_eq: dict[str, list[int]] = defaultdict(list)
    by_op: dict[str, list[int]] = defaultdict(list)
    for b, m in enumerate(metas):
        eq_str = f"{m['a']}{m['op']}{m['b']}={m['ans']}"
        hit = int(preds[b] == m["ans"])
        per_eq[eq_str].append(hit)
        by_op[m["op"]].append(hit)

    summary: dict = {
        "acc": acc,
        "add_acc": round(100.0 * float(np.mean(by_op["+"])) , 2) if by_op["+"] else None,
        "sub_acc": round(100.0 * float(np.mean(by_op["-"])) , 2) if by_op["-"] else None,
        "per_eq": {k: round(100.0 * float(np.mean(v)), 1) for k, v in sorted(per_eq.items())},
        "total": M,
    }

    # Area-opposed 2-AFC when grounded 3D scenes are present
    if metas and metas[0]["grounded"]:
        areas = np.array([m["fg_area"] for m in metas], dtype=np.float64)
        opp_ok = 0
        opp_tot = 0
        for i in range(M):
            for j in range(M):
                if ans[i] > ans[j] and areas[i] < areas[j]:
                    opp_ok += int(errors[i, ans[i] - 1] < errors[i, ans[j] - 1])
                    opp_ok += int(errors[j, ans[j] - 1] < errors[j, ans[i] - 1])
                    opp_tot += 2
        summary["area_opposed_acc"] = round(100.0 * opp_ok / opp_tot, 2) if opp_tot > 0 else None
        summary["area_opposed_decisions"] = opp_tot

    return errors, summary


def build_stage4_eval_suite(
    eval_scene_bank: dict[int, list[tuple[np.ndarray, int]]],
    seed: int = 404,
    seen_per_eq: int = 4,
    heldout_grounded_per_eq: int = 25,
    heldout_sym_per_eq: int = 16,
) -> dict[str, list[tuple[np.ndarray, dict]]]:
    """Build deterministic held-out Stage-4 evaluation clip sets."""
    rng = random.Random(seed)
    seen_sym = [
        render_arithmetic_clip(eq, rng, scene_bank=None)
        for eq in TRAIN_EQS
        for _ in range(seen_per_eq)
    ]
    heldout_grounded = [
        render_arithmetic_clip(eq, rng, scene_bank=eval_scene_bank)
        for eq in HELD_OUT_EQS
        for _ in range(heldout_grounded_per_eq)
    ]
    heldout_sym = [
        render_arithmetic_clip(eq, rng, scene_bank=None)
        for eq in HELD_OUT_EQS
        for _ in range(heldout_sym_per_eq)
    ]
    return {
        "seen_sym": seen_sym,
        "heldout_grounded": heldout_grounded,
        "heldout_sym": heldout_sym,
    }


def evaluate_stage4(
    enc,
    tgt,
    pred,
    eval_suite: dict[str, list[tuple[np.ndarray, dict]]],
    device: torch.device,
    batch_size: int = 32,
) -> dict:
    """Run all Stage-4 native JEPA arithmetic evaluations (4A, 4B-full, 4B-operands, 4C)."""
    _, eval_4a = _score_arithmetic_clips(enc, tgt, pred, eval_suite["seen_sym"], ctx_slots=6, device=device, batch_size=batch_size)
    _, eval_4b_full = _score_arithmetic_clips(enc, tgt, pred, eval_suite["heldout_grounded"], ctx_slots=6, device=device, batch_size=batch_size)
    _, eval_4b_ops = _score_arithmetic_clips(enc, tgt, pred, eval_suite["heldout_grounded"], ctx_slots=4, device=device, batch_size=batch_size)
    _, eval_4c = _score_arithmetic_clips(enc, tgt, pred, eval_suite["heldout_sym"], ctx_slots=6, device=device, batch_size=batch_size)
    return {
        "eval_4a_seen_sym": eval_4a,
        "eval_4b_heldout_grounded": eval_4b_full,
        "eval_4b_heldout_ops": eval_4b_ops,
        "eval_4c_heldout_sym": eval_4c,
    }
