"""Stage 2 native JEPA evaluations: Static Cardinality (Eval A), Successor (Eval B), and Give-N (Eval C).

All three evaluations are 100% native JEPA prediction-error rankings (zero supervised readout / linear probes):
  - Eval A (Static Cardinality): Given only Slot 0 (static 3D scene, no pointing), predict Slot 7's 3x3 signing-panel
    tokens and rank candidate signs S(1)..S(6). Reports overall 6-way accuracy (chance 16.7%), per-count accuracy
    (N=1..6), and area-opposed 2-AFC accuracy (pairs where N_high > N_low and fg_area_high < fg_area_low; chance 50%).
  - Eval B (Successor / Next-Sign): On ordered counting clips with N >= 2, at active pointing slot s = active_slots[k]
    (k >= 1), given slots 0..s-1 plus the 247 non-sign tokens of slot s, predict the 9 signing-panel tokens of slot s
    and rank S(1)..S(6) (chance 16.7%). Future slots s+1..7 are neutralized before target encoding to prevent leakage.
  - Eval C (Give-N Knower-Level Profile): Groups held-out scenes into area-matched 6-way trials (one scene each of
    M = 1..6). Given requested sign S(N), selects the scene with lowest row-normalized Slot-7 sign prediction error.
    Reports exact Give-N accuracy per N = 1..6 (chance 16.7%) to track 1-knower -> 2-knower -> 3-knower -> CP-knower.
"""

from __future__ import annotations

import contextlib
import glob
import io
import json
import os
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
import webdataset as wds

from jepaeval.vjepa import IMAGENET_MEAN, IMAGENET_STD

from .stage2_data import PANEL_SIZE, REST_XY, draw_pointer, stamp_sign


def sign_token_indices(slot: int, grid: int = 16) -> torch.Tensor:
    """Return the 9 token indices for the top-left 3x3 signing panel in `slot`."""
    base = slot * grid * grid
    return torch.tensor([base + r * grid + c for r in range(3) for c in range(3)], dtype=torch.long)


def all_sign_token_mask(slots: int = 8, grid: int = 16) -> torch.Tensor:
    """Boolean mask [slots * grid * grid] that is True on the 3x3 signing panel in every slot."""
    m = torch.zeros(slots, grid, grid, dtype=torch.bool)
    m[:, :3, :3] = True
    return m.flatten()


def load_stage2_clips(data_dir: str, max_clips: int | None = None) -> list[tuple[np.ndarray, dict]]:
    """Load (frames uint8 [32, 128, 128, 3], meta dict) list from a Stage-2 WebDataset arm directory."""
    shards = sorted(glob.glob(os.path.join(data_dir, "train", "possible", "*.tar")))
    if not shards:
        raise FileNotFoundError(f"no shards under {data_dir}/train/possible")
    out: list[tuple[np.ndarray, dict]] = []
    for s in wds.WebDataset(shards, shardshuffle=False, empty_check=False):
        with np.load(io.BytesIO(s["clip.npz"])) as z:
            frames = z["frames"]
        meta = json.loads(s["meta.json"].decode())
        out.append((frames, meta))
        if max_clips is not None and len(out) >= max_clips:
            break
    return out


def _norm_clips(clips_u8: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    """uint8 [B, T, H, W, 3] -> normalized float [B, 3, T, H, W]."""
    return (clips_u8.permute(0, 4, 1, 2, 3).float() / 255.0 - mean) / std


def _amp_ctx(device: torch.device):
    if device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _make_static_candidates(slot0_frames: np.ndarray) -> np.ndarray:
    """Build 6 leak-free static clips [6, 32, 128, 128, 3] from Slot 0 frames [4, 128, 128, 3].

    Slots 0..6 hold the static Slot 0 frames (neutral sign S(0), resting pointer, zero counting cues).
    Slot 7 holds the same static frame with candidate sign S(c) stamped for c in 1..6.
    """
    base = np.tile(slot0_frames, (8, 1, 1, 1))  # [32, 128, 128, 3]
    cands = np.repeat(base[None], 6, axis=0)    # [6, 32, 128, 128, 3]
    for c in range(1, 7):
        for f in range(28, 32):
            stamp_sign(cands[c - 1, f], c)
    return cands


@torch.no_grad()
def compute_static_error_matrix(
    enc,
    tgt,
    pred,
    samples: list[tuple[np.ndarray, dict]],
    device: torch.device,
    batch_size: int = 32,
) -> np.ndarray:
    """Compute [M, 6] L2 prediction error matrix on Slot 7's 9 signing-panel tokens from Slot 0 context only."""
    enc.eval()
    tgt.eval()
    pred.eval()
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1, 1)

    grid = enc.grid
    ctx_1d = torch.arange(grid * grid, device=device, dtype=torch.long)  # Slot 0 (256 tokens)
    tg_1d = sign_token_indices(7, grid).to(device)                       # Slot 7 signing panel (9 tokens)

    M = len(samples)
    errors = np.zeros((M, 6), dtype=np.float32)

    for start in range(0, M, batch_size):
        chunk = samples[start : start + batch_size]
        B = len(chunk)
        # Build leak-free static candidate clips: [B, 6, 32, 128, 128, 3]
        cands_np = np.stack([_make_static_candidates(fr[:4]) for fr, _ in chunk], axis=0)

        # Predict Slot 7 sign tokens once per scene using Slot 0 context (identical across all 6 candidates)
        x0 = _norm_clips(torch.from_numpy(cands_np[:, 0]).to(device), mean, std)
        ctx = ctx_1d.unsqueeze(0).expand(B, -1)
        tg = tg_1d.unsqueeze(0).expand(B, -1)
        with _amp_ctx(device):
            z = enc(x0, keep=ctx)
            p = pred(z, ctx, tg).float()  # [B, 9, D]

        # Score all 6 candidate target signs with EMA target encoder
        for c in range(6):
            xc = _norm_clips(torch.from_numpy(cands_np[:, c]).to(device), mean, std)
            with _amp_ctx(device):
                h = tgt(xc).float()
                h = F.layer_norm(h, (h.size(-1),))
            ht = torch.gather(h, 1, tg[..., None].expand(-1, -1, h.shape[-1]))
            err = (p - ht).pow(2).mean(dim=(1, 2))  # [B]
            errors[start : start + B, c] = err.cpu().numpy()

    return errors


def score_eval_a(errors: np.ndarray, metas: list[dict]) -> dict:
    """Eval A: Static Cardinality (6-way accuracy, per-count accuracy, and area-opposed 2-AFC)."""
    ns = np.array([m["n"] for m in metas], dtype=np.int64)
    areas = np.array([m["fg_area"] for m in metas], dtype=np.float64)
    preds = errors.argmin(axis=1) + 1  # 1..6

    overall = float((preds == ns).mean() * 100.0)
    per_n = {}
    for k in range(1, 7):
        mask = ns == k
        per_n[str(k)] = round(float((preds[mask] == k).mean() * 100.0), 2) if mask.any() else None

    # Area-opposed pairs: i has MORE objects than j (n_i > n_j), but SMALLER total foreground area (area_i < area_j)
    opp_correct = 0
    opp_total = 0
    M = len(metas)
    for i in range(M):
        for j in range(M):
            if ns[i] > ns[j] and areas[i] < areas[j]:
                # 2-AFC on clip i: does model prefer true sign n_i over distractor n_j?
                opp_correct += int(errors[i, ns[i] - 1] < errors[i, ns[j] - 1])
                # 2-AFC on clip j: does model prefer true sign n_j over distractor n_i?
                opp_correct += int(errors[j, ns[j] - 1] < errors[j, ns[i] - 1])
                opp_total += 2
    area_opposed_acc = round(100.0 * opp_correct / opp_total, 2) if opp_total > 0 else None

    return {
        "acc": round(overall, 2),
        "per_n": per_n,
        "area_opposed_acc": area_opposed_acc,
        "area_opposed_decisions": opp_total,
    }


def score_eval_c_give_n(errors: np.ndarray, metas: list[dict]) -> dict:
    """Eval C: Give-N knower-level profile (area-matched 6-way trials, chance 16.7% per N)."""
    by_n: dict[int, list[int]] = defaultdict(list)
    for idx, m in enumerate(metas):
        by_n[int(m["n"])].append(idx)
    if any(len(by_n[k]) == 0 for k in range(1, 7)):
        return {"acc": None, "per_n": {}, "n_trials": 0}

    # Sort each count bucket by fg_area so trial t pairs scenes of similar visual area across M = 1..6
    for k in range(1, 7):
        by_n[k].sort(key=lambda idx: metas[idx]["fg_area"])
    n_trials = min(len(by_n[k]) for k in range(1, 7))

    raw_hits = {k: 0 for k in range(1, 7)}
    norm_hits = {k: 0 for k in range(1, 7)}
    for t in range(n_trials):
        idxs = [by_n[k][t] for k in range(1, 7)]  # row m has true count M = m+1
        mat = errors[idxs, :]                     # [6 scenes, 6 requested signs]
        mat_norm = mat - mat.mean(axis=1, keepdims=True)
        for c in range(6):
            if int(mat[:, c].argmin()) == c:
                raw_hits[c + 1] += 1
            if int(mat_norm[:, c].argmin()) == c:
                norm_hits[c + 1] += 1

    per_n = {str(k): round(100.0 * norm_hits[k] / n_trials, 2) for k in range(1, 7)}
    per_n_raw = {str(k): round(100.0 * raw_hits[k] / n_trials, 2) for k in range(1, 7)}
    overall = round(float(np.mean(list(per_n.values()))), 2)
    return {
        "acc": overall,
        "per_n": per_n,
        "per_n_raw": per_n_raw,
        "n_trials": n_trials,
    }


@torch.no_grad()
def eval_successor(
    enc,
    tgt,
    pred,
    samples: list[tuple[np.ndarray, dict]],
    device: torch.device,
    batch_size: int = 32,
) -> dict:
    """Eval B: Sequential successor prediction on ordered clips with N >= 2 (chance 16.7%).

    For each clip with N >= 2, evaluates at its last active pointing slot s = active_slots[N - 1]
    (where the model has seen S(1)..S(N-1) and sees the pointer land on object N, and must predict S(N)).
    Future slots s+1..7 are neutralized to static Slot 0 frames so tgt cannot leak Slot 7's sign.
    """
    enc.eval()
    tgt.eval()
    pred.eval()
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1, 1)

    grid = enc.grid
    tps = grid * grid
    # Group eligible clips (N >= 2) by target slot s so every batch shares identical ctx/tg index tensors
    by_slot: dict[int, list[tuple[np.ndarray, dict]]] = defaultdict(list)
    for fr, meta in samples:
        if meta["n"] >= 2:
            sl = int(meta["active_slots"][-1])
            by_slot[sl].append((fr, meta))

    correct = 0
    total = 0
    per_target: dict[int, list[int]] = defaultdict(list)

    for sl, items in sorted(by_slot.items()):
        tg_1d = sign_token_indices(sl, grid).to(device)
        tg_set = set(tg_1d.tolist())
        ctx_list = [i for i in range((sl + 1) * tps) if i not in tg_set]
        ctx_1d = torch.tensor(ctx_list, device=device, dtype=torch.long)

        for start in range(0, len(items), batch_size):
            chunk = items[start : start + batch_size]
            B = len(chunk)
            # Neutralize slots sl+1..7 to static Slot 0 frames to prevent future-sign leakage
            base_clips = []
            for fr, _ in chunk:
                c_fr = fr.copy()
                for fut_sl in range(sl + 1, 8):
                    c_fr[fut_sl * 4 : (fut_sl + 1) * 4] = fr[:4]
                base_clips.append(c_fr)
            base_arr = np.stack(base_clips, axis=0)  # [B, 32, 128, 128, 3]

            # Encode context once (signing panel of slot sl is NOT in ctx_1d)
            x_ctx = _norm_clips(torch.from_numpy(base_arr).to(device), mean, std)
            ctx = ctx_1d.unsqueeze(0).expand(B, -1)
            tg = tg_1d.unsqueeze(0).expand(B, -1)
            with _amp_ctx(device):
                z = enc(x_ctx, keep=ctx)
                p = pred(z, ctx, tg).float()  # [B, 9, D]

            errs = np.zeros((B, 6), dtype=np.float32)
            for c in range(1, 7):
                cand = base_arr.copy()
                for b in range(B):
                    for f in range(sl * 4, (sl + 1) * 4):
                        stamp_sign(cand[b, f], c)
                xc = _norm_clips(torch.from_numpy(cand).to(device), mean, std)
                with _amp_ctx(device):
                    h = tgt(xc).float()
                    h = F.layer_norm(h, (h.size(-1),))
                ht = torch.gather(h, 1, tg[..., None].expand(-1, -1, h.shape[-1]))
                errs[:, c - 1] = (p - ht).pow(2).mean(dim=(1, 2)).cpu().numpy()

            preds = errs.argmin(axis=1) + 1
            for b, (_, meta) in enumerate(chunk):
                true_sign = int(meta["step_signs"][-1])
                hit = int(preds[b] == true_sign)
                correct += hit
                total += 1
                per_target[true_sign].append(hit)

    acc = round(100.0 * correct / total, 2) if total > 0 else None
    per_n = {str(k): round(100.0 * float(np.mean(v)), 2) for k, v in sorted(per_target.items())}
    return {"acc": acc, "per_n": per_n, "total": total}


def evaluate_stage2(
    enc,
    tgt,
    pred,
    eval_samples: list[tuple[np.ndarray, dict]],
    device: torch.device,
    batch_size: int = 32,
) -> dict:
    """Run all three native JEPA Stage-2 evaluations (Eval A, Eval B, Eval C)."""
    metas = [m for _, m in eval_samples]
    errors = compute_static_error_matrix(enc, tgt, pred, eval_samples, device=device, batch_size=batch_size)
    eval_a = score_eval_a(errors, metas)
    eval_c = score_eval_c_give_n(errors, metas)
    eval_b = eval_successor(enc, tgt, pred, eval_samples, device=device, batch_size=batch_size)
    return {"eval_a": eval_a, "eval_b": eval_b, "eval_c": eval_c}
