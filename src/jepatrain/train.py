"""Track B: train a small video JEPA from scratch on possible v2 clips, under the GPU compute guard.

Masks (shared across a batch, resampled every step):
  prefix  (p_prefix)  : context = the first c time slots, target = the rest (the reveal-locked test's shape)
  short tube          : 8 spatial blocks of ~15% area, masked over all slots (V-JEPA short-range)
  long tube           : 2 spatial blocks of ~70% area, masked over all slots (V-JEPA long-range)
Loss: L1 (V-JEPA) or L2 between predictor output and the layer-normed EMA target encoder, on target tokens,
plus optionally `pool_weight` x the same distance between per-slot token averages of prediction and target.
Why L2/pooled: the L1 optimum is the per-token median, which under uncertain object positions is "no object",
so an L1 model is least surprised by missing objects (the add/delete asymmetry seen in Track A and run 1).
"""

from __future__ import annotations

import argparse
import copy
import faulthandler
import glob
import json
import math
import os
import random
import time

import torch
import torch.nn.functional as F

from jepaeval.guard import ComputeGuard
from jepaeval.vjepa import IMAGENET_MEAN, IMAGENET_STD

from .data import PossibleClips, heldout_res, parse_mix_specs
from .device import autocast_ctx, max_memory_gb, resolve_device
from .evaluate import TrainedSurprise, evaluate_all
from .model import Encoder, LatentSlotHead, Predictor


def latest_ckpt(out: str) -> str | None:
    cks = sorted(glob.glob(os.path.join(out, "ckpt_*.pt")))
    return cks[-1] if cks else None


def write_ckpt(out: str, step: int, state: dict, keep: int) -> str:
    """Atomic (tmp + rename), so neither a resume nor the B2 syncer can see a half-written file.
    Keeps the newest `keep` checkpoints."""
    path = os.path.join(out, f"ckpt_{step:06d}.pt")
    tmp = path + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)
    for old in sorted(glob.glob(os.path.join(out, "ckpt_*.pt")))[:-keep]:
        os.remove(old)
    return path


def tube_mask(rng: random.Random, grid: int, n_blocks: int, scale: float) -> torch.Tensor:
    m = torch.zeros(grid, grid, dtype=torch.bool)
    for _ in range(n_blocks):
        area = scale * grid * grid
        ar = math.exp(rng.uniform(math.log(0.75), math.log(1.5)))
        h = max(1, min(grid, round(math.sqrt(area * ar))))
        w = max(1, min(grid, round(math.sqrt(area / ar))))
        r, c = rng.randrange(grid - h + 1), rng.randrange(grid - w + 1)
        m[r:r + h, c:c + w] = True
    return m.flatten()


def sample_masks(rng: random.Random, slots: int, grid: int, p_prefix: float,
                 p_slot0: float = 0.0, p_slot6: float = 0.0, static_shapes: bool = False):
    G, N = grid * grid, slots * grid * grid
    u = rng.random()
    if u < p_prefix:
        v = rng.random()
        if v < p_slot0:
            c = 1
        elif v < p_slot0 + p_slot6:
            c = slots - 2
        else:
            c = rng.randint(1, slots - 1)
        return "prefix", torch.arange(c * G), torch.arange(c * G, N)
    kind, nb, sc = ("short", 8, 0.15) if u < p_prefix + (1 - p_prefix) / 2 else ("long", 2, 0.7)
    while True:
        m = tube_mask(rng, grid, nb, sc)
        if 0.1 * G <= (~m).sum() and m.sum() > 0:
            break
    if static_shapes:
        target_k = max(1, min(G - 1, round((0.65 if kind == "short" else 0.80) * G)))
        cur_k = int(m.sum().item())
        if cur_k < target_k:
            false_idx = torch.nonzero(~m, as_tuple=False).squeeze(-1).tolist()
            for i in rng.sample(false_idx, target_k - cur_k):
                m[i] = True
        elif cur_k > target_k:
            true_idx = torch.nonzero(m, as_tuple=False).squeeze(-1).tolist()
            for i in rng.sample(true_idx, cur_k - target_k):
                m[i] = False
    tgt = m.repeat(slots)
    idx = torch.arange(N)
    return kind, idx[~tgt], idx[tgt]


def change_mask(clips: torch.Tensor, ctx_frames: int, tubelet: int, patch: int, thresh: float) -> torch.Tensor:
    """Prefix masks: which target tokens show something different from the last context frame.

    clips uint8 [B, T, H, W, 3]; the targets are every token from frame ctx_frames on (slot-major, as the
    prefix mask orders them). A token is changed when, in any of its tubelet's frames, the patch's mean
    (over pixels) of the max-channel absolute difference from frame ctx_frames - 1 exceeds `thresh` (0-255).
    Returns bool [B, n_target_tokens]."""
    B, T, H, W, _ = clips.shape
    if ctx_frames % tubelet or not 0 < ctx_frames < T:
        raise ValueError(f"bad context {ctx_frames} for T={T}, tubelet {tubelet}")
    x = clips.float()
    d = (x[:, ctx_frames:] - x[:, ctx_frames - 1:ctx_frames]).abs().amax(-1)       # [B, Tt, H, W]
    g = H // patch
    d = d.view(B, -1, g, patch, g, patch).mean((3, 5))                              # [B, Tt, g, g]
    d = d.view(B, -1, tubelet, g, g).amax(2)                                        # [B, S_t, g, g]
    return (d > thresh).flatten(1)


def per_slot(tgt_idx: torch.Tensor, tokens_per_slot: int) -> int:
    """Number of target tokens in each slot; raises unless every slot that has targets has the same number."""
    counts = torch.bincount(tgt_idx // tokens_per_slot)
    counts = counts[counts > 0]
    if not (counts == counts[0]).all():
        raise ValueError(f"uneven target tokens per slot: {counts.tolist()}")
    return int(counts[0])


def sigreg_cov_loss(x: torch.Tensor) -> torch.Tensor:
    """Variance hinge + normalized off-diagonal covariance loss against rollout drift/collapse."""
    x = x.float()
    x_c = x - x.mean(dim=0, keepdim=True)
    std = torch.sqrt(x_c.var(dim=0, unbiased=False) + 1e-4)
    var_loss = F.relu(1.0 - std).mean()
    m, d = x_c.shape
    cov = (x_c.T @ x_c) / max(1, m - 1)
    off = cov - torch.diag(cov.diag())
    return var_loss + off.pow(2).sum() / d


def moment_match_loss(p: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    """Zero-bias std + covariance matching against target tokens (exact 0.0 when p == h)."""
    p, h = p.float(), h.float()
    p_c = p - p.mean(dim=0, keepdim=True)
    h_c = h - h.mean(dim=0, keepdim=True)
    p_std = torch.sqrt(p_c.var(dim=0, unbiased=False) + 1e-4)
    h_std = torch.sqrt(h_c.var(dim=0, unbiased=False) + 1e-4)
    m = max(1, p_c.shape[0] - 1)
    cov_p = (p_c.T @ p_c) / m
    cov_h = (h_c.T @ h_c) / m
    return (p_std - h_std).pow(2).mean() + (cov_p - cov_h).pow(2).mean()


def compute_residual_pseudo_labels(
    z: torch.Tensor,
    h: torch.Tensor,
    pred: Predictor,
    enc: Encoder,
    motor: torch.Tensor | None,
    n_ctx_slots: int,
    z_thresh: float = 1.4,
    cos_thresh: float = 0.68,
    min_tokens: int = 2,
    max_tokens: int = 36,
) -> tuple[torch.Tensor, float]:
    """D2 Predictor-Residual Self-Distillation (100% purely latent, zero pixel differencing, zero tokseg).

    Predicts each context slot s >= 1 from slot s - 1 conditioned on motor/camera proprioception, finds
    4-connected high-residual token clusters per slot, and links cluster identities across slots purely by
    EMA target-encoder (`h`) cosine similarity. Returns `(pseudo_lab [B, n_ctx_slots * G], fg_frac)`.
    """
    from scipy import ndimage
    import numpy as np

    B = z.shape[0]
    G = enc.tokens_per_slot
    grid = enc.grid
    S = enc.slots
    D = z.shape[-1]
    dev = z.device
    if n_ctx_slots < 3:
        return torch.zeros((B, n_ctx_slots * G), dtype=torch.long, device=dev), 0.0

    with torch.no_grad():
        n_pairs = n_ctx_slots - 1
        z_prev = z.detach().view(B, n_ctx_slots, G, D)[:, :-1].reshape(B * n_pairs, G, D)
        base_s = torch.arange(n_pairs, device=dev) * G
        tok_g = torch.arange(G, device=dev)
        ctx_1 = (base_s[:, None] + tok_g[None, :]).unsqueeze(0).expand(B, -1, -1).reshape(B * n_pairs, G)
        tgt_1 = ctx_1 + G
        mot_1 = (
            motor.unsqueeze(1).expand(B, n_pairs, S, -1).reshape(B * n_pairs, S, -1)
            if motor is not None else None
        )
        p_1 = pred(z_prev, ctx_1, tgt_1, motor=mot_1).float()
        h_next = h.detach().view(B, S, G, D)[:, 1:n_ctx_slots].reshape(B * n_pairs, G, D)
        resid = (p_1 - h_next).pow(2).mean(dim=-1).view(B, n_pairs, grid, grid).cpu().numpy()
        h_np = F.normalize(h.detach().view(B, S, G, D)[:, :n_ctx_slots].float(), dim=-1).cpu().numpy()

    struct = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
    pseudo = np.zeros((B, n_ctx_slots, grid, grid), dtype=np.int64)
    for b in range(B):
        tracks: dict[int, np.ndarray] = {}
        next_tid = 1
        for s_idx in range(n_pairs):
            r_map = resid[b, s_idx]
            thr = float(r_map.mean() + z_thresh * r_map.std())
            sal = r_map > thr
            cc, n_cc = ndimage.label(sal, structure=struct)
            used_tids: set[int] = set()
            slot_h = h_np[b, s_idx + 1].reshape(grid, grid, D)
            for cid in range(1, n_cc + 1):
                m = cc == cid
                cnt = int(m.sum())
                if cnt < min_tokens or cnt > max_tokens:
                    continue
                proto = slot_h[m].mean(axis=0)
                nrm = float(np.linalg.norm(proto))
                if nrm < 1e-6:
                    continue
                proto = proto / nrm
                best_tid, best_sim = None, cos_thresh
                for tid, tvec in tracks.items():
                    if tid in used_tids:
                        continue
                    sim = float(np.dot(proto, tvec))
                    if sim > best_sim:
                        best_sim, best_tid = sim, tid
                if best_tid is None:
                    best_tid = next_tid
                    next_tid += 1
                    tracks[best_tid] = proto
                else:
                    upd = 0.5 * tracks[best_tid] + 0.5 * proto
                    tracks[best_tid] = upd / max(1e-6, float(np.linalg.norm(upd)))
                used_tids.add(best_tid)
                pseudo[b, s_idx + 1, m] = best_tid

    fg_frac = float((pseudo > 0).mean())
    return torch.from_numpy(pseudo).to(device=dev, dtype=torch.long).flatten(1), fg_frac


def slot_masks_to_pseudo_labels(
    masks: torch.Tensor,
    max_bg_frac: float = 0.18,
    min_tokens_per_slot: int = 2,
    conf_thresh: float = 0.45,
) -> tuple[torch.Tensor, float]:
    """Convert DINOSAUR decoder slot masks [B, S_c, K, G] into per-token pseudo object IDs [B, S_c * G].

    Slots covering > max_bg_frac of a clip's tokens are background (label 0); compact high-confidence slots
    retain their temporally tracked slot IDs (1..K) for within-slot SupCon self-distillation.
    """
    with torch.no_grad():
        B, Sc, K, G = masks.shape
        conf, argm = masks.max(dim=2)              # [B, Sc, G]
        lab = torch.zeros((B, Sc, G), dtype=torch.long, device=masks.device)
        total_tok = Sc * G
        min_tok = max(min_tokens_per_slot, int(min_tokens_per_slot * Sc * 0.5))
        max_tok = int(max_bg_frac * total_tok)
        for b in range(B):
            ab = argm[b]
            cb = conf[b]
            for k in range(K):
                m = (ab == k) & (cb >= conf_thresh)
                cnt = int(m.sum().item())
                if min_tok <= cnt <= max_tok:
                    lab[b][m] = k + 1
        fg_frac = float((lab > 0).float().mean().item())
        return lab.flatten(1), fg_frac


def compute_ls_pseudo_labels(
    h_raw: torch.Tensor,
    rank: int = 8,
    z_mad: float = 4.0,
    min_fg: float = 0.02,
    max_fg: float = 0.08,
    cos_thr: float = 0.40,
    max_clusters: int = 16,
    grid: int = 0,
    r0: float = 0.0,
    v_t: float = 0.0,
    ignore_margin: bool = False,
    static_pack: bool | None = None,
) -> tuple[torch.Tensor, float, float]:
    """D4/D5 Self-Supervised Low-Rank + Sparse (L+S) latent instance discovery (zero labels, zero fixed slots).

    In moving-camera scenes with textured backgrounds, the scene background spans a low-rank subspace `L` of
    the EMA target encoder's tokens `h_raw [B, N, D]`, while discrete objects (moving or stationary) emerge as
    sparse residual outliers `S = hc - L`. Adaptive MAD thresholding isolates sparse foreground tokens, and
    greedy highest-residual-seeded cosine-prototype clustering on `S` (with optional spatiotemporal cone
    constraint `dsp <= r0 + v_t * |dt|` when `grid > 0 and r0 > 0`) dynamically splits distinct instances
    without a fixed slot cap. Returns `(labels [B, N] long, fg_frac, mean_n_clusters)`.
    """
    import numpy as np

    with torch.no_grad(), torch.autocast(device_type=h_raw.device.type, enabled=False):
        B, N, D = h_raw.shape
        dev = h_raw.device
        use_tpu = dev.type == "tpu"
        if static_pack is None:
            static_pack = use_tpu
        hc = h_raw.float() - h_raw.float().mean(dim=1, keepdim=True)
        k = min(int(rank), D - 1, N - 1)
        # Fast Cholesky-QR randomized subspace iteration (2 power iters, tiny qxq eigh)
        q = min(D, k + 8)
        gen = torch.Generator(device="cpu").manual_seed(0)
        Q = torch.randn(B, D, q, dtype=torch.float32, generator=gen).to(dev)
        eye_q = torch.eye(q, device="cpu" if use_tpu else dev, dtype=torch.float32).unsqueeze(0)
        for _ in range(2):
            Y = torch.bmm(hc, Q)                                      # [B, N, q]
            Z = torch.bmm(hc.transpose(1, 2), Y)                      # [B, D, q]
            G = torch.bmm(Z.transpose(1, 2), Z)                       # [B, q, q]
            if use_tpu:
                G_c = G.cpu()
                Z_c = Z.cpu()
                scale_c = G_c.diagonal(dim1=-2, dim2=-1).mean(dim=-1, keepdim=True).unsqueeze(-1).clamp(min=1e-6)
                L_c = torch.linalg.cholesky(G_c / scale_c + 1e-5 * eye_q)
                Q = torch.linalg.solve_triangular(
                    L_c, (Z_c / scale_c.sqrt()).transpose(1, 2), upper=False
                ).transpose(1, 2).to(dev)
            else:
                scale = G.diagonal(dim1=-2, dim2=-1).mean(dim=-1, keepdim=True).unsqueeze(-1).clamp(min=1e-6)
                L = torch.linalg.cholesky(G / scale + 1e-5 * eye_q)
                Q = torch.linalg.solve_triangular(L, (Z / scale.sqrt()).transpose(1, 2), upper=False).transpose(1, 2)
        B_mat = torch.bmm(hc, Q)                                      # [B, N, q]
        C_small = torch.bmm(B_mat.transpose(1, 2), B_mat).cpu()       # [B, q, q]
        _, eig_s = torch.linalg.eigh(C_small)                         # ascending
        Vk = torch.bmm(Q, eig_s[:, :, -k:].to(dev))                   # [B, D, k]
        S = hc - torch.bmm(torch.bmm(hc, Vk), Vk.transpose(1, 2))    # [B, N, D]
        err = S.norm(dim=-1)                                          # [B, N]

        med = err.median(dim=1, keepdim=True).values
        mad = (err - med).abs().median(dim=1, keepdim=True).values.clamp(min=1e-6)
        thr_mad = med + z_mad * mad
        thr_lo = torch.quantile(err, 1.0 - max_fg, dim=1, keepdim=True)
        thr_hi = torch.quantile(err, 1.0 - min_fg, dim=1, keepdim=True)
        thr = thr_mad.clamp(min=thr_lo, max=thr_hi)
        S_norm = F.normalize(S, dim=-1)
        labels_np = np.zeros((B, N), dtype=np.int64)

        if static_pack:
            # Static-shape top-k gather avoids dynamic boolean indexing / nonzero on TorchTPU.
            top_k = min(N, max(2, int(math.ceil(max_fg * N)) + 4))
            top_err, top_idx = torch.topk(err, top_k, dim=1)
            top_S = torch.gather(S_norm, 1, top_idx.unsqueeze(-1).expand(-1, -1, D))
            top_S_np = top_S.cpu().numpy()
            top_err_np = top_err.cpu().numpy()
            top_idx_np = top_idx.cpu().numpy()
            thr_np = thr.cpu().numpy()
            per_b_sf, per_b_ef, per_b_tok = [], [], []
            counts_np = np.zeros(B, dtype=np.int64)
            for b in range(B):
                keep = top_err_np[b] >= thr_np[b, 0]
                per_b_sf.append(top_S_np[b, keep])
                per_b_ef.append(top_err_np[b, keep])
                per_b_tok.append(top_idx_np[b, keep])
                counts_np[b] = int(keep.sum())
            if int(counts_np.max()) < 2:
                return torch.from_numpy(labels_np).to(dev), 0.0, 0.0
            sf_all = np.concatenate(per_b_sf, axis=0)
            ef_all = np.concatenate(per_b_ef, axis=0)
            tok_all = np.concatenate(per_b_tok, axis=0)
        else:
            fg = err >= thr                                           # [B, N]
            # Pack ONLY sparse foreground tokens in a single GPU->CPU sync; cluster in lightweight 1D NumPy
            counts_np = fg.sum(dim=1).cpu().numpy()
            if int(counts_np.max()) < 2:
                return torch.from_numpy(labels_np).to(dev), 0.0, 0.0
            flat_fg = fg.reshape(-1)
            sf_all = S_norm.reshape(-1, D)[flat_fg].cpu().numpy()
            ef_all = err.reshape(-1)[flat_fg].cpu().numpy()
            tok_all = torch.nonzero(fg, as_tuple=False)[:, 1].cpu().numpy()

        offset = 0
        n_cls_list = []
        use_sp = grid > 0 and r0 > 0.0
        G_cell = grid * grid if use_sp else 1
        for b in range(B):
            m = int(counts_np[b])
            if m < 2:
                offset += m
                n_cls_list.append(0)
                continue
            sf = sf_all[offset : offset + m]                          # [m, D]
            ef = ef_all[offset : offset + m]                          # [m]
            tok_idx = tok_all[offset : offset + m]                    # [m]
            offset += m

            if use_sp:
                tb = (tok_idx // G_cell).astype(np.float32)
                rem = tok_idx % G_cell
                yb = (rem // grid).astype(np.float32)
                xb = (rem % grid).astype(np.float32)
            assigned = np.zeros(m, dtype=np.int64)
            unassigned = np.ones(m, dtype=bool)
            cid = 0
            for _ in range(max_clusters):
                if not unassigned.any():
                    break
                seed = int(np.argmax(np.where(unassigned, ef, -1.0)))
                nbrs = unassigned & ((sf @ sf[seed]) >= cos_thr)
                if use_sp:
                    sp_ok = np.hypot(yb - yb[seed], xb - xb[seed]) <= (r0 + v_t * np.abs(tb - tb[seed]))
                    nbrs = nbrs & sp_ok
                if not nbrs.any():
                    nbrs[seed] = True
                proto = sf[nbrs].mean(axis=0)
                pn = float(np.linalg.norm(proto))
                if pn > 1e-8:
                    proto = proto / pn
                mem = unassigned & ((sf @ proto) >= cos_thr)
                if use_sp:
                    mem = mem & sp_ok
                if not mem.any():
                    mem[seed] = True
                cid += 1
                assigned[mem] = cid
                unassigned &= ~mem
            if cid > 0:
                cnts = np.bincount(assigned, minlength=cid + 1)
                valid = cnts >= 2
                valid[0] = False
                n_cls_list.append(int(valid.sum()))
                assigned = np.where(valid[assigned], assigned, 0)
            else:
                n_cls_list.append(0)
            labels_np[b, tok_idx] = assigned

        if ignore_margin:
            err_np = err.cpu().numpy()
            med_np = med.cpu().numpy()
            labels_np = np.where((labels_np == 0) & (err_np >= med_np), -1, labels_np)

        fg_frac = float((labels_np > 0).mean())
        mean_ncls = float(sum(n_cls_list) / max(1, len(n_cls_list)))
        return torch.from_numpy(labels_np).to(dev), fg_frac, mean_ncls


def compute_pool_loss(p: torch.Tensor, ht: torch.Tensor, B: int, S_t: int, pg: int, grid: int, dist) -> torch.Tensor:
    pp, hp = (v.view(B, S_t, -1, v.shape[-1]).mean(2) for v in (p, ht))
    pool_loss = dist(pp - hp).mean()
    if pg > 1:
        cell = grid // pg
        pp_g, hp_g = (
            v.view(B, S_t, pg, cell, pg, cell, v.shape[-1]).mean(dim=(3, 5))
            for v in (p, ht)
        )
        pool_loss = 0.5 * pool_loss + 0.5 * dist(pp_g - hp_g).mean()
    return pool_loss


def compute_latent_rollout_loss(
    enc: Encoder,
    pred: Predictor,
    tgt: Encoder,
    clips_u8: torch.Tensor,
    x: torch.Tensor,
    act: torch.Tensor | None,
    is_seq: torch.Tensor | None,
    rollout_steps: int,
    pool_weight: float,
    pool_grid: int,
    change_weight: float,
    sigreg_weight: float,
    dist,
    k_override: int | None = None,
) -> torch.Tensor | None:
    """Sequential-only change-weighted sliding-window continuous latent rollout + moment matching."""
    B = x.shape[0]
    G = enc.tokens_per_slot
    T_slot = enc.tubelet
    S = enc.slots
    P = enc.patch
    slots_67 = torch.arange(6 * G, 8 * G, device=x.device)
    ctx_0_5 = torch.arange(6 * G, device=x.device).unsqueeze(0)
    tgt_s6 = torch.arange(6 * G, 7 * G, device=x.device).unsqueeze(0)

    clip_losses = []
    for b in range(B):
        seq_t = int(is_seq[b].item()) if is_seq is not None else 1
        if seq_t == 0:
            continue
        clip_ch = None
        if seq_t == 2:
            s_end = S - 1
            K = min(int(k_override if k_override is not None else rollout_steps), s_end - 2 + 1)
            s_start = s_end - K + 1
            if change_weight > 0:
                diff_clip = (clips_u8[b, 1:].float() - clips_u8[b, :-1].float()).abs().mean(-1).max(0).values
                clip_ch = diff_clip.reshape(enc.grid, P, enc.grid, P).amax((1, 3)).reshape(-1) > 8.0
        elif k_override is not None:
            K = min(int(k_override), S - 2)
            s_end = S - 2
            s_start = s_end - K + 1
        else:
            fr = clips_u8[b].float()
            active = [
                sl for sl in range(1, S - 1)
                if float(((fr[sl * T_slot] - fr[(sl - 1) * T_slot]).abs().mean(-1) > 5.0).float().mean()) > 0.002
            ]
            if len(active) < 4:
                continue
            s_min = active[0] + 2
            s_end = active[-1]
            k_avail = s_end - s_min + 1
            if k_avail < 2:
                continue
            K = min(int(rollout_steps), k_avail)
            s_start = s_end - K + 1

        n_pad = 6 - s_start
        if n_pad > 0:
            x0 = torch.cat([x[b : b + 1, :, :T_slot]] * n_pad + [x[b : b + 1, :, : s_start * T_slot]], dim=2)
        else:
            x0 = x[b : b + 1, :, : 6 * T_slot]
        z_cur = enc(x0)

        with torch.no_grad():
            b_tgt = torch.zeros((K, 3, enc.frames, x.shape[-2], x.shape[-1]), device=x.device, dtype=x.dtype)
            for i, s_t in enumerate(range(s_start, s_end + 1)):
                slot_fr = x[b, :, s_t * T_slot : (s_t + 1) * T_slot]
                b_tgt[i, :, 6 * T_slot : 7 * T_slot] = slot_fr
                b_tgt[i, :, 7 * T_slot : 8 * T_slot] = slot_fr
            h_all = tgt(b_tgt, keep=slots_67.unsqueeze(0).expand(K, -1)).float()
            h_s6 = F.layer_norm(h_all, (h_all.size(-1),))[:, :G]

        act_b = act[b : b + 1] if act is not None else None
        for i, s_t in enumerate(range(s_start, s_end + 1)):
            p_s = pred(z_cur, ctx_0_5, tgt_s6, act=act_b).float()
            ht_s = h_s6[i : i + 1]
            if change_weight > 0:
                diff = (clips_u8[b, s_t * T_slot : (s_t + 1) * T_slot].float()
                        - clips_u8[b, (s_t - 1) * T_slot : s_t * T_slot].float()).abs().mean(-1).max(0).values
                ch = diff.reshape(enc.grid, P, enc.grid, P).amax((1, 3)).reshape(-1) > 8.0
                if clip_ch is not None:
                    ch = ch | clip_ch
                w = 1.0 + change_weight * ch.float()
                tok_l = (dist(p_s - ht_s).mean(-1)[0] * w).sum() / w.sum()
            else:
                tok_l = dist(p_s - ht_s).mean()
            step_l = tok_l
            if pool_weight:
                step_l = step_l + pool_weight * compute_pool_loss(p_s, ht_s, 1, 1, pool_grid, enc.grid, dist)
            if sigreg_weight:
                step_l = step_l + sigreg_weight * moment_match_loss(p_s[0], ht_s[0])
            clip_losses.append(step_l)
            if i < K - 1:
                p_norm = F.layer_norm(p_s, (p_s.size(-1),))
                z_next = (p_norm * enc.norm.weight.detach() + enc.norm.bias.detach()).to(z_cur.dtype)
                z_cur = torch.cat([z_cur[:, G:], z_next], dim=1)

    if not clip_losses:
        return None
    return torch.stack(clip_losses).mean()


def corrupt_labels(lab: torch.Tensor, flip: float, merge: bool) -> torch.Tensor:
    """Object-label branch, tolerance test: degrade the per-token object labels lab [B, N] (0 = no object) the
    way an imperfect unsupervised grouper might. merge: in each clip, the objects present are paired at random
    and each pair shares one label (an odd one out keeps its own). flip: each token, with probability flip,
    takes a label drawn uniformly from the labels present in its clip (background included; may redraw its
    own). The corruption of a clip is a fixed function of its labels (a generator seeded from them), so a clip
    gets the same errors every time it is seen, as from a real grouper, instead of noise that averages out over
    epochs. Returns a new tensor; merge is applied before flip."""
    if not 0.0 <= flip <= 1.0:
        raise ValueError(f"flip must be in [0, 1], got {flip}")
    lab = lab.clone()
    w = torch.arange(1, lab.shape[1] + 1, device=lab.device)
    for b in range(lab.shape[0]):
        gen = torch.Generator().manual_seed(int((lab[b] * w).sum()) * 1000003 + int(lab[b].sum()))
        if merge:
            ids = lab[b].unique()
            ids = ids[ids > 0]
            ids = ids[torch.randperm(len(ids), generator=gen, device="cpu").to(ids.device)]
            for i in range(0, len(ids) - 1, 2):
                lab[b][lab[b] == ids[i + 1]] = ids[i]
        if flip > 0:
            present = lab[b].unique()
            hit = torch.rand(lab.shape[1], generator=gen, device="cpu").to(lab.device) < flip
            pick = torch.randint(len(present), (int(hit.sum()),), generator=gen, device="cpu").to(lab.device)
            lab[b][hit] = present[pick]
    return lab


def supcon(e: torch.Tensor, lab: torch.Tensor, tau: float, k: int,
           gen: torch.Generator | None = None, slot: torch.Tensor | None = None,
           negatives: str = "clean", sample_mode: str = "uniform") -> torch.Tensor | None:
    """Object-label branch: supervised contrastive loss over each clip's context tokens. e [B, N, d] (unit norm),
    lab [B, N] object label (0 = no object). Up to k tokens per clip; anchors are object tokens with another
    token of the same object among them; every other sampled token is a negative.
    sample_mode="fg" prioritizes all labelled foreground tokens (up to k // 2) and fills the remainder with
    random background tokens so sparse object tokens (~3% of a clip) are not starved out of the k-token draw.
    None when no token qualifies as an anchor: a long tube mask can leave only background cells as context
    (the mask is shared by the batch), and then there is nothing to group.
    slot [B, N] (each token's time slot) switches on clean negatives, for labels from an imperfect grouper: the
    contrast runs over the whole batch; positives are same-label tokens of the clip (any slot), and negatives are
    every token of the other clips plus labelled tokens of another label in the anchor's own slot. Unlabelled
    tokens of the clip, and other-label tokens of other slots, are left out: a grouper that misses an object or
    switches its id over time would otherwise mark the object's own tokens as negatives. (Run 25 Nov: other clips
    as negatives let the loss be solved by a per-clip signature; grouping and count collapsed.)
    negatives="slot" (with slot) keeps the contrast inside each clip: positives as above (any slot), negatives are
    the other-label or unlabelled tokens of the anchor's own slot only."""
    B, N, _ = e.shape
    if N > k:
        if sample_mode == "fg":
            idxs = []
            max_fg = k // 2
            lab_s = lab.detach().cpu() if e.device.type == "tpu" else lab
            s_dev = lab_s.device
            s_gen = gen if (gen is None or gen.device == s_dev) else None
            for b in range(B):
                fg_i = torch.nonzero(lab_s[b] > 0, as_tuple=False).squeeze(-1)
                bg_i = torch.nonzero(lab_s[b] == 0, as_tuple=False).squeeze(-1)
                if len(fg_i) > max_fg:
                    fg_i = fg_i[torch.randperm(len(fg_i), device=s_dev, generator=s_gen)[:max_fg]]
                n_bg = k - len(fg_i)
                if len(bg_i) >= n_bg:
                    bg_i = bg_i[torch.randperm(len(bg_i), device=s_dev, generator=s_gen)[:n_bg]]
                else:
                    # Fallback if a clip has > k//2 fg tokens and very few bg tokens: prefer non-ignored (>= 0) tokens
                    need = n_bg - len(bg_i)
                    pool = torch.nonzero(lab_s[b] >= 0, as_tuple=False).squeeze(-1)
                    if len(pool) >= need:
                        extra = pool[torch.randperm(len(pool), device=s_dev, generator=s_gen)[:need]]
                    else:
                        extra = torch.randperm(N, device=s_dev, generator=s_gen)[:need]
                    bg_i = torch.cat([bg_i, extra])
                idxs.append(torch.cat([fg_i, bg_i]))
            idx = torch.stack(idxs).to(e.device)
        elif sample_mode == "uniform":
            s_dev = torch.device("cpu") if e.device.type == "tpu" else e.device
            s_gen = gen if (gen is None or gen.device == s_dev) else None
            idx = torch.stack([torch.randperm(N, device=s_dev, generator=s_gen)[:k] for _ in range(B)]).to(e.device)
        else:
            raise ValueError(f"sample_mode must be 'uniform' or 'fg', got {sample_mode!r}")
        e = torch.gather(e, 1, idx[..., None].expand(-1, -1, e.shape[-1]))
        lab = torch.gather(lab, 1, idx)
        if slot is not None:
            slot = torch.gather(slot, 1, idx)
    if slot is not None and negatives == "clean":
        return _supcon_clean(e, lab, slot, tau)
    if negatives not in ("clean", "slot"):
        raise ValueError(f"negatives must be 'clean' or 'slot', got {negatives!r}")
    eye = torch.eye(e.shape[1], dtype=torch.bool, device=e.device)
    pos = (lab[:, :, None] == lab[:, None, :]) & (lab[:, :, None] > 0) & ~eye
    n_pos = pos.sum(-1)
    valid_neg = (lab[:, None, :] >= 0) & ~pos & ~eye
    keep = (pos | valid_neg) if slot is None else (pos | ((slot[:, :, None] == slot[:, None, :]) & valid_neg))
    has_neg = (keep & ~pos).any(dim=-1)
    anchor = (n_pos > 0) & has_neg
    if not anchor.any():
        return None
    sim = (e @ e.transpose(1, 2)).float() / tau                      # [B, k, k]
    sim = sim.masked_fill(~keep, float("-inf"))
    logp = sim - torch.logsumexp(sim, -1, keepdim=True)
    per = -(logp.masked_fill(~pos, 0.0)).sum(-1) / n_pos.clamp(min=1)
    return torch.where(anchor, per, torch.zeros_like(per)).sum() / anchor.sum().clamp(min=1)


def _supcon_clean(e: torch.Tensor, lab: torch.Tensor, slot: torch.Tensor, tau: float) -> torch.Tensor | None:
    """supcon with clean negatives over the batch (see supcon). e [B, k, d], lab and slot [B, k]."""
    B, k, d = e.shape
    e, lab, slot = e.reshape(B * k, d), lab.reshape(-1), slot.reshape(-1)
    clip = torch.arange(B, device=e.device).repeat_interleave(k)
    same = clip[:, None] == clip[None, :]
    eye = torch.eye(B * k, dtype=torch.bool, device=e.device)
    pos = same & (lab[:, None] == lab[None, :]) & (lab[:, None] > 0) & ~eye
    neg = (~same & (lab[None, :] >= 0)) | ((slot[:, None] == slot[None, :]) & (lab[None, :] > 0) & (lab[:, None] != lab[None, :]))
    n_pos = pos.sum(-1)
    anchor = (n_pos > 0) & neg.any(dim=-1)
    if not anchor.any():
        return None
    sim = ((e @ e.T).float() / tau).masked_fill(~(pos | neg), float("-inf"))
    logp = sim - torch.logsumexp(sim, -1, keepdim=True)
    per = -(logp.masked_fill(~pos, 0.0)).sum(-1) / n_pos.clamp(min=1)
    return torch.where(anchor, per, torch.zeros_like(per)).sum() / anchor.sum().clamp(min=1)


def main():
    ap = argparse.ArgumentParser(prog="jepatrain")
    ap.add_argument("--data", default="/mnt/data/jepamath/v2")
    ap.add_argument("--placement-data", help="frozen paired visible-placement schedule and demonstration bank")
    ap.add_argument("--placement-arm", choices=("control", "treatment"))
    ap.add_argument("--early-data", default=None,
                    help="curriculum: train on this data for the first --early-steps steps, then on --data")
    ap.add_argument("--early-steps", type=int, default=0)
    ap.add_argument("--mix-data", default=None, help="also draw training clips from this dataset or comma-separated "
                    "datasets (small; every loader worker reads all of it)")
    ap.add_argument("--mix-frac", type=str, default="0", help="share(s) of clips drawn from --mix-data (float or "
                    "comma-separated list matching --mix-data)")
    ap.add_argument("--init-ckpt", default=None,
                    help="fine-tune: start enc/pred/tgt (and the mask head) from this full ckpt_*.pt, with a fresh "
                         "optimizer and schedule from step 0 (ignored once the run has its own checkpoint)")
    ap.add_argument("--heldout", required=True, help="held-out triples at --res (jepatrain.data.build_heldout)")
    ap.add_argument("--res", type=int, required=True, help="input px; v2 is rendered at 256")
    ap.add_argument("--patch", type=int, default=8)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=1500)
    ap.add_argument("--ema", type=float, nargs=2, default=(0.996, 1.0))
    ap.add_argument("--p-prefix", type=float, default=0.5)
    ap.add_argument("--p-slot0", type=float, default=0.0,
                    help="fraction of prefix masks forced to c=1 (slot 0 -> slots 1..7)")
    ap.add_argument("--p-slot6", type=float, default=0.0,
                    help="fraction of prefix masks forced to c=slots-2 (slots 0..5 -> slots 6..7)")
    ap.add_argument("--loss", choices=("l1", "l2"), default="l1")
    ap.add_argument("--pool-weight", type=float, default=0.0,
                    help="weight of the per-slot pooled (position-free) prediction loss")
    ap.add_argument("--pool-grid", type=int, default=1,
                    help="spatial pyramid grid (pg x pg) for prefix pool_weight loss (default 1 = full-slot)")
    ap.add_argument("--change-weight", type=float, default=0.0,
                    help="prefix masks: target tokens that differ from the last context frame weigh 1 + this in the "
                         "token loss (a dropped object is ~1%% of tokens and otherwise barely moves the loss)")
    ap.add_argument("--change-thresh", type=float, default=10.0, help="pixel difference (0-255) for 'changed'")
    ap.add_argument("--mask-weight", type=float, default=0.0,
                    help="object-label branch (flag name kept for old runs): weight of a supervised contrastive loss that groups the encoder's context "
                         "tokens by rendered object (needs shards from prep_cloud --tokseg). 0 = label-free")
    ap.add_argument("--label-flip", type=float, default=0.0,
                    help="object-label tolerance test: fraction of token labels redrawn at random (see corrupt_labels)")
    ap.add_argument("--label-merge", action="store_true",
                    help="object-label tolerance test: objects merged in random pairs (see corrupt_labels)")
    ap.add_argument("--mask-negatives", choices=("clip", "clean", "slot"), default="clip",
                    help="clip: every other token of the clip is a negative (renderer labels). clean: for grouper "
                         "labels; unlabelled and other-slot tokens of the clip are left out and the other clips' "
                         "tokens are negatives (see supcon; failed via a clip shortcut). slot: negatives only from "
                         "the anchor's own slot of its own clip")
    ap.add_argument("--mask-tau", type=float, default=0.1)
    ap.add_argument("--mask-tokens", type=int, default=384, help="tokens per clip in the contrastive loss")
    ap.add_argument("--mask-sample", choices=("uniform", "fg"), default="uniform",
                    help="uniform: draw --mask-tokens uniformly; fg: include all labelled tokens (up to k//2) + random bg fill")
    ap.add_argument("--mask-head", choices=("mlp", "linear", "none"), default="mlp",
                    help="projection head before SupCon: mlp (default), linear, or none (Identity directly on encoder Layer 8)")
    ap.add_argument("--allow-unlabelled", action="store_true",
                    help="treat clips missing tokseg.npy as all-zero unlabelled when --mask-weight > 0 (e.g. mixing labelled Stage-0 with unlabelled v4b)")
    ap.add_argument("--dim", type=int, default=384)
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--pred-dim", type=int, default=256)
    ap.add_argument("--pred-depth", type=int, default=4)
    ap.add_argument("--num-actions", type=int, default=0,
                    help="action-conditioned predictor classes (0 = disabled, 4 = passive/+1/-1/halt)")
    ap.add_argument("--motor-dim", type=int, default=0,
                    help="continuous per-slot robot/camera proprioception dim (0 = disabled, 10 = C10-Move V-JEPA 2-AC)")
    ap.add_argument("--act-drop", type=float, default=0.0,
                    help="per-clip dropout probability replacing action with 0 during training")
    ap.add_argument("--resid-distill-weight", type=float, default=0.0,
                    help="D2 predictor-residual self-distillation contrastive weight (purely latent, zero pixel diff/tokseg)")
    ap.add_argument("--resid-start-step", type=int, default=0,
                    help="first step to enable D2 predictor-residual self-distillation")
    ap.add_argument("--resid-z-thresh", type=float, default=1.4,
                    help="per-slot z-score threshold for high-residual latent peaks in D2")
    ap.add_argument("--resid-cos-thresh", type=float, default=0.68,
                    help="EMA target cosine similarity threshold for temporal track linking in D2")
    ap.add_argument("--slot-weight", type=float, default=0.0,
                    help="D3 Latent DINOSAUR / Slot-JEPA auxiliary EMA-feature reconstruction weight (0 = disabled)")
    ap.add_argument("--num-slots", type=int, default=12,
                    help="number of competitive latent slots in D3 LatentSlotHead")
    ap.add_argument("--slot-dim", type=int, default=192,
                    help="slot hidden dimension in D3 LatentSlotHead")
    ap.add_argument("--slot-supcon-weight", type=float, default=0.0,
                    help="D3 self-distillation SupCon weight using compact slot assignments (0 = disabled)")
    ap.add_argument("--slot-supcon-start", type=int, default=5000,
                    help="step to start D3 slot-guided SupCon self-distillation after slots stabilize")
    ap.add_argument("--ls-weight", type=float, default=0.0,
                    help="D4 Low-Rank + Sparse (L+S) EMA-subspace self-distillation SupCon weight (0 = disabled)")
    ap.add_argument("--ls-start", type=int, default=5000,
                    help="step to start D4 L+S self-distillation after low-rank background stabilizes")
    ap.add_argument("--ls-rank", type=int, default=8,
                    help="low-rank background subspace rank k for D4 L+S decomposition")
    ap.add_argument("--ls-z-mad", type=float, default=4.0,
                    help="robust MAD multiplier for adaptive sparse foreground detection in D4 L+S")
    ap.add_argument("--ls-cos-thr", type=float, default=0.40,
                    help="cosine similarity threshold on sparse residual S for dynamic instance clustering in D4")
    ap.add_argument("--ls-min-fg", type=float, default=0.02,
                    help="minimum per-clip foreground token fraction clamp in D4 L+S")
    ap.add_argument("--ls-max-fg", type=float, default=0.08,
                    help="maximum per-clip foreground token fraction clamp in D4 L+S")
    ap.add_argument("--ls-teacher", default=None,
                    help="D5 optional frozen label-free teacher weights_*.pt for stationary L+S distillation")
    ap.add_argument("--ls-r0", type=float, default=0.0,
                    help="D5 same-slot spatial radius (in tokens) for L+S clustering (0 = disabled)")
    ap.add_argument("--ls-vt", type=float, default=0.0,
                    help="D5 per-slot motion slack (tokens/slot) for L+S clustering")
    ap.add_argument("--ls-margin-ignore", action="store_true",
                    help="D7 mark unlabelled L+S tokens with err >= median as -1 (ignored, not BG negatives)")
    ap.add_argument("--ls-negatives", choices=("clip", "slot", "clean"), default="clip",
                    help="D7 negative-sampling mode for L+S SupCon ('slot' = same-slot only, 'clean' = batch clean)")
    ap.add_argument("--ls-max-clusters", type=int, default=16,
                    help="D8 maximum dynamic L+S clusters per clip")
    ap.add_argument("--rollout-prob", type=float, default=0.0,
                    help="fraction of prefix steps that also unroll multi-step continuous latent rollout loss")
    ap.add_argument("--rollout-steps", type=int, default=3,
                    help="number of trailing slots unrolled continuously during latent rollout loss")
    ap.add_argument("--sigreg-weight", type=float, default=0.0,
                    help="variance + off-diagonal covariance penalty on unrolled latent tokens")
    ap.add_argument("--eval-every", type=int, default=2500)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--duty", type=float, default=0.5)
    ap.add_argument("--power-ceiling", type=float, default=200.0)
    ap.add_argument("--temp-ceiling", type=float, default=83.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto", choices=("auto", "cuda", "tpu", "cpu"),
                    help="compute device ('auto' picks cuda -> TorchTPU 'tpu' -> cpu)")
    ap.add_argument("--compile", default="none", choices=("none", "default", "tpu", "inductor"),
                    help="optional torch.compile backend for training forward modules")
    ap.add_argument("--static-masks", action="store_true",
                    help="pad/trim tube masks to fixed token counts (auto-enabled on TPU with --compile)")
    ap.add_argument("--ckpt-every", type=int, default=500, help="full-state checkpoint ckpt_<step>.pt cadence")
    ap.add_argument("--keep-ckpts", type=int, default=2, help="local ckpt_*.pt files kept (newest)")
    ap.add_argument("--resume", action="store_true", help="resume from the newest ckpt_*.pt in --out (must exist)")
    ap.add_argument("--auto-resume", action="store_true",
                    help="resume if --out holds a ckpt_*.pt, else start at step 0 (preemptible cloud runs)")
    ap.add_argument("--hang-timeout", type=float, default=900,
                    help="dump every thread's stack and exit if one step (or 3x this for an eval) takes longer; "
                         "0 disables. py-spy/gdb cannot attach here (ptrace_scope=1), so this is the hang probe")
    a = ap.parse_args()
    if (a.label_flip or a.label_merge) and not a.mask_weight:
        raise SystemExit("--label-flip/--label-merge corrupt the object labels: they need --mask-weight > 0")
    if a.allow_unlabelled and not a.mask_weight:
        raise SystemExit("--allow-unlabelled needs --mask-weight > 0")
    if a.allow_unlabelled and a.mask_negatives == "clean":
        raise SystemExit("--allow-unlabelled cannot be combined with --mask-negatives clean (cross-clip contrast)")
    if bool(a.early_data) != bool(a.early_steps) or not 0 <= a.early_steps < a.steps:
        raise SystemExit("--early-data and --early-steps go together, with 0 < --early-steps < --steps")
    try:
        mix_specs = parse_mix_specs(a.mix_data, a.mix_frac)
    except ValueError as e:
        raise SystemExit(f"invalid --mix-data/--mix-frac: {e}") from e
    if len(mix_specs) == 0:
        a.mix_frac = 0.0
    elif len(mix_specs) == 1:
        a.mix_frac = mix_specs[0][1]
    else:
        a.mix_frac = [f for _, f in mix_specs]
    if a.mix_data and a.early_data:
        raise SystemExit("--mix-data with a curriculum is not supported")
    if a.p_slot0 < 0 or a.p_slot6 < 0 or a.p_slot0 + a.p_slot6 > 1.0:
        raise SystemExit("--p-slot0 and --p-slot6 must be >= 0 and sum to <= 1.0")
    if a.pool_grid < 1 or (a.res // a.patch) % a.pool_grid != 0:
        raise SystemExit("--pool-grid must be >= 1 and divide (res // patch)")

    if bool(a.placement_data) != bool(a.placement_arm) or (a.placement_data and (a.mix_data or a.early_data or a.mask_weight)):
        ap.error("placement schedule requires one arm and plain, unmixed training")

    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    dev = resolve_device(a.device)
    dev_type = dev.type
    use_cuda = dev_type == "cuda"
    use_tpu = dev_type == "tpu"
    static_masks = bool(a.static_masks or (use_tpu and a.compile != "none"))
    if use_tpu and a.compile != "none" and not a.static_masks:
        print(f"[train] auto-enabling --static-masks for TPU compile backend={a.compile}", flush=True)
    print(f"[train] device={dev} compile={a.compile} static_masks={static_masks}", flush=True)
    guard = ComputeGuard(duty=a.duty, temp_ceiling_c=a.temp_ceiling, power_ceiling_w=a.power_ceiling, device=dev)

    enc = Encoder(img=a.res, patch=a.patch, dim=a.dim, depth=a.depth, heads=a.dim // 64).to(dev)
    pred = Predictor(enc, dim=a.pred_dim, depth=a.pred_depth, heads=a.pred_dim // 32,
                     num_actions=a.num_actions, motor_dim=a.motor_dim).to(dev)
    tgt = copy.deepcopy(enc).requires_grad_(False)
    ls_teacher = None
    if a.ls_teacher:
        t_ck = torch.load(a.ls_teacher, map_location="cpu", weights_only=True)
        ls_teacher = Encoder(img=a.res, patch=a.patch, dim=a.dim, depth=a.depth, heads=a.dim // 64).to(dev)
        ls_teacher.load_state_dict(t_ck["tgt"] if "tgt" in t_ck else t_ck["enc"])
        ls_teacher.eval().requires_grad_(False)
        print(f"[train] loaded frozen L+S teacher from {a.ls_teacher}", flush=True)
    if a.mask_head == "mlp":
        head = torch.nn.Sequential(torch.nn.Linear(a.dim, a.dim), torch.nn.GELU(), torch.nn.Linear(a.dim, 64)).to(dev)
    elif a.mask_head == "linear":
        head = torch.nn.Linear(a.dim, 64).to(dev)
    else:
        head = torch.nn.Identity()
    has_head = (bool(a.mask_weight) or bool(a.resid_distill_weight) or bool(a.slot_supcon_weight) or bool(a.ls_weight)) and a.mask_head != "none"
    slot_head = (
        LatentSlotHead(a.dim, enc.grid, num_slots=a.num_slots, slot_dim=a.slot_dim, motor_dim=a.motor_dim).to(dev)
        if a.slot_weight > 0 else None
    )
    mods = [enc, pred]
    if has_head:
        mods.append(head)
    if slot_head is not None:
        mods.append(slot_head)
    params = [p for m in mods for p in m.parameters()]
    decay = [p for p in params if p.ndim >= 2]
    no_decay = [p for p in params if p.ndim < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.wd}, {"params": no_decay, "weight_decay": 0}],
                            lr=a.lr, betas=(0.9, 0.95))
    step = 0
    ck_path = latest_ckpt(a.out)
    if a.resume and ck_path is None:
        raise FileNotFoundError(f"--resume: no ckpt_*.pt in {a.out}")
    if (a.resume or a.auto_resume) and ck_path is not None:
        ck = torch.load(ck_path, map_location="cpu" if use_tpu else dev, weights_only=False)
        enc.load_state_dict(ck["enc"]); pred.load_state_dict(ck["pred"]); tgt.load_state_dict(ck["tgt"])
        opt.load_state_dict(ck["opt"]); step = ck["step"]; rng.setstate(ck["rng"])
        if has_head:
            head.load_state_dict(ck["head"])
        if slot_head is not None and "slot_head" in ck:
            slot_head.load_state_dict(ck["slot_head"])
        print(f"[train] resumed from {ck_path} at step {step}", flush=True)
    elif a.init_ckpt:
        ck = torch.load(a.init_ckpt, map_location="cpu" if use_tpu else dev, weights_only=False)
        enc.load_state_dict(ck["enc"]); tgt.load_state_dict(ck["tgt"])
        if a.num_actions > 0 and "act_embed.weight" not in ck["pred"]:
            incompat = pred.load_state_dict(ck["pred"], strict=False)
            if set(incompat.missing_keys) != {"act_embed.weight"} or incompat.unexpected_keys:
                raise RuntimeError(f"unexpected init_ckpt pred keys: {incompat}")
        else:
            pred.load_state_dict(ck["pred"])
        if has_head:
            if "head" in ck:
                head.load_state_dict(ck["head"])
            elif a.mask_weight > 0:
                raise KeyError(f"{a.init_ckpt} has no mask head but --mask-weight > 0")
            else:
                print("[train] initialising fresh projection head for --resid-distill-weight", flush=True)
        print(f"[train] initialised from {a.init_ckpt} (its step {ck['step']}); fresh optimizer, step 0", flush=True)
    def _maybe_compile(mod):
        if mod is None or a.compile == "none":
            return mod
        if a.compile == "default":
            return torch.compile(mod)
        return torch.compile(mod, backend=a.compile)

    enc_fn = _maybe_compile(enc)
    pred_fn = _maybe_compile(pred)
    tgt_fn = _maybe_compile(tgt)
    ls_teacher_fn = _maybe_compile(ls_teacher)
    _use_foreach = True

    with open(os.path.join(a.out, "args.json"), "w") as f:
        json.dump(vars(a), f, indent=1)
    n_params = sum(p.numel() for p in params)
    print(f"[train] encoder+predictor {n_params / 1e6:.1f}M params, tokens/clip {enc.slots * enc.tokens_per_slot}", flush=True)

    # start the loader workers before the held-out set is in memory, so forked workers don't carry it
    n_cpus = os.cpu_count() or a.workers
    n_workers = min(a.workers, n_cpus)
    if n_workers < a.workers:
        print(f"[train] clamping DataLoader workers {a.workers} -> {n_workers} (os.cpu_count()={n_cpus})", flush=True)
    with open(a.heldout + ".ids.json") as f:
        exclude = set(json.load(f))
    def make_loader(data, ctx=None):
        return torch.utils.data.DataLoader(PossibleClips(data, exclude, a.res, seed=a.seed + step,
                                                         tokseg=bool(a.mask_weight), mix_data=a.mix_data,
                                                         mix_frac=a.mix_frac, allow_unlabelled=a.allow_unlabelled,
                                                         tokseg_shape=(enc.slots, enc.grid, enc.grid),
                                                         return_action=bool(a.num_actions > 0),
                                                         return_seq=bool(a.rollout_prob > 0),
                                                         return_motor=bool(a.motor_dim > 0),
                                                         motor_shape=(enc.slots, a.motor_dim)),
                                           batch_size=a.batch, num_workers=n_workers, pin_memory=use_cuda,
                                           persistent_workers=True, prefetch_factor=4, multiprocessing_context=ctx)
    early = a.early_data is not None and step < a.early_steps
    if a.placement_data:
        from .placement import PlacementBatches, placement_mask
        batches = PlacementBatches(a.placement_data, a.data, a.placement_arm, step, a.steps, a.batch)
        loader = torch.utils.data.DataLoader(batches, batch_size=None, num_workers=n_workers, pin_memory=use_cuda)
    else:
        loader = make_loader(a.early_data if early else a.data)
    it = iter(loader)
    if early:
        print(f"[train] curriculum: {a.early_data} until step {a.early_steps}, then {a.data}", flush=True)
    triples = torch.load(a.heldout, weights_only=False)
    if {t["seed_id"] for t in triples} != exclude:
        raise RuntimeError("held-out ids file does not match the held-out triples")
    if heldout_res(triples) != a.res:
        raise ValueError(f"held-out set is {heldout_res(triples)} px but --res is {a.res}")
    mean = torch.tensor(IMAGENET_MEAN, device=dev).view(1, 3, 1, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=dev).view(1, 3, 1, 1, 1)
    sj = TrainedSurprise(enc, tgt, pred, guard, device=str(dev))
    logf = open(os.path.join(a.out, "log.jsonl"), "a")
    acc = {}
    t_last = time.monotonic()

    def lr_at(s):
        if s < a.warmup:
            return a.lr * s / a.warmup
        q = (s - a.warmup) / max(1, a.steps - a.warmup)
        return 1e-6 + (a.lr - 1e-6) * 0.5 * (1 + math.cos(math.pi * q))

    def save_ckpt():
        state = {"enc": enc.state_dict(), "pred": pred.state_dict(), "tgt": tgt.state_dict(),
                 "opt": opt.state_dict(), "step": step, "rng": rng.getstate(),
                 "num_actions": a.num_actions, "motor_dim": a.motor_dim}
        if has_head:
            state["head"] = head.state_dict()
        if slot_head is not None:
            state["slot_head"] = slot_head.state_dict()
        write_ckpt(a.out, step, state, a.keep_ckpts)

    def arm(mult=1.0):
        if a.hang_timeout:
            faulthandler.dump_traceback_later(a.hang_timeout * mult, exit=True)

    def do_eval():
        arm(3)
        t0 = time.monotonic()
        r = evaluate_all(sj, triples)
        torch.save(r["raw"], os.path.join(a.out, f"eval_raw_{step:06d}.pt"))
        rec = {"eval_step": step, "reveal": r["reveal"], "probes": r["probes"], "eval_s": round(time.monotonic() - t0, 1)}
        logf.write(json.dumps(rec) + "\n"); logf.flush()
        rv = r["reveal"]["post_reveal"]
        print(f"[eval {step}] imp>ctl {rv['imp>ctl']['acc']:.1f} add {rv['by']['imp=add']['imp>ctl']['acc']:.1f} "
              f"delete {rv['by']['imp=delete']['imp>ctl']['acc']:.1f} | probes {r['probes']}", flush=True)
        torch.save({"enc": enc.state_dict(), "pred": pred.state_dict(), "tgt": tgt.state_dict(),
                    "step": step, "num_actions": a.num_actions, "motor_dim": a.motor_dim},
                   os.path.join(a.out, f"weights_{step:06d}.pt"))

    placement_steps = {5000, 10000, 30000, 60000, a.steps}
    def placement_eval():
        from .placement_eval import score
        arm(3)
        score(a.placement_data, "dev", a.out, step, enc, tgt, pred)
        if step == a.steps:
            score(a.placement_data, "seed0", a.out, step, enc, tgt, pred)
        if step and step % a.eval_every != 0 and step != a.steps:
            path = os.path.join(a.out, f"weights_{step:06d}.pt")
            torch.save({"enc":enc.state_dict(), "pred":pred.state_dict(), "tgt":tgt.state_dict(), "step":step}, path+".tmp")
            os.replace(path+".tmp", path)

    if a.placement_data and (step == 0 or step in placement_steps):
        placement_eval()
    if (step == 0 or step % a.eval_every == 0 or step == a.steps) and not os.path.exists(os.path.join(a.out, f"weights_{step:06d}.pt")):
        do_eval()
    enc.train(); pred.train()
    while step < a.steps:
        arm()
        if early and step >= a.early_steps:
            # spawned workers: forked ones would carry the held-out set, which is in memory by now
            del it, loader
            loader = make_loader(a.data, ctx="spawn"); it = iter(loader); early = False
            print(f"[train] curriculum: step {step}, switched to {a.data}", flush=True)
        batch = next(it)
        act = is_seq = motor = None
        if isinstance(batch, (tuple, list)):
            idx = 0
            clips = batch[idx].to(dev, non_blocking=use_cuda); idx += 1
            if a.mask_weight:
                tokseg = batch[idx].to(dev, non_blocking=use_cuda); idx += 1
            if a.num_actions > 0:
                act = batch[idx].to(dev, non_blocking=use_cuda); idx += 1
            if a.rollout_prob > 0:
                is_seq = batch[idx].to(dev, non_blocking=use_cuda); idx += 1
            if a.motor_dim > 0:
                motor = batch[idx].to(dev, non_blocking=use_cuda); idx += 1
        else:
            clips = batch.to(dev, non_blocking=use_cuda)
        if a.mask_weight:
            if tuple(tokseg.shape[1:]) != (enc.slots, enc.grid, enc.grid):
                raise ValueError(f"tokseg {tuple(tokseg.shape)} does not match the encoder's tokens "
                                 f"({enc.slots}, {enc.grid}, {enc.grid})")
            seglab = tokseg.flatten(1).long()
            if a.label_flip or a.label_merge:
                seglab = corrupt_labels(seglab, a.label_flip, a.label_merge)
        if act is not None and a.act_drop > 0:
            drop_m = torch.rand(act.shape, device=dev) < a.act_drop
            if is_seq is not None:
                drop_m = drop_m & (is_seq == 0)
            act = torch.where(drop_m, torch.zeros_like(act), act)
        if a.placement_data:
            kind, ctx, tg = placement_mask(batches.cutoffs[step], a.seed, step, enc.slots, enc.grid)
        else:
            kind, ctx, tg = sample_masks(rng, enc.slots, enc.grid, a.p_prefix, a.p_slot0, a.p_slot6,
                                         static_shapes=static_masks)
        B = clips.shape[0]
        ctx, tg = ctx.to(dev).unsqueeze(0).expand(B, -1), tg.to(dev).unsqueeze(0).expand(B, -1)
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        with guard:
            x = (clips.permute(0, 4, 1, 2, 3).float() / 255 - mean) / std
            with autocast_ctx(dev, dtype=torch.bfloat16, enabled=(dev_type in ("cuda", "tpu"))):
                with torch.no_grad():
                    h_raw = tgt_fn(x).float()
                    h = F.layer_norm(h_raw, (h_raw.size(-1),))
                    ht = torch.gather(h, 1, tg[..., None].expand(-1, -1, h.shape[-1]))
                z = enc_fn(x, keep=ctx)
                p = pred_fn(z, ctx, tg, act=act, motor=motor).float()
                dist = (lambda d: d.abs()) if a.loss == "l1" else (lambda d: d.pow(2))
                if a.change_weight and kind == "prefix":
                    ch = change_mask(clips, int(ctx.shape[1]) // enc.tokens_per_slot * enc.tubelet, enc.tubelet,
                                     enc.patch, a.change_thresh)
                    w = 1.0 + a.change_weight * ch.float()
                    tok_loss = (dist(p - ht).mean(-1) * w).sum() / w.sum()
                    changed_frac = float(ch.float().mean())
                else:
                    tok_loss = dist(p - ht).mean()
                    changed_frac = None
                loss = tok_loss
                if a.pool_weight:
                    # target tokens are slot-major with the same count per slot (prefix: whole slots;
                    # tubes: the same spatial cells in every slot), so a reshape groups them by slot
                    S_t = tg.shape[1] // per_slot(tg[0], enc.tokens_per_slot)
                    pool_loss = compute_pool_loss(p, ht, B, S_t, a.pool_grid if kind == "prefix" else 1, enc.grid, dist)
                    loss = tok_loss + a.pool_weight * pool_loss
                sigreg_main = None
                if a.sigreg_weight > 0 and a.rollout_prob == 0:
                    sigreg_main = sigreg_cov_loss(z.reshape(-1, z.size(-1)))
                    loss = loss + a.sigreg_weight * sigreg_main
                roll_loss = None
                if a.rollout_prob > 0 and kind == "prefix" and rng.random() < a.rollout_prob:
                    roll_loss = compute_latent_rollout_loss(
                        enc, pred, tgt, clips, x, act, is_seq, a.rollout_steps,
                        a.pool_weight, a.pool_grid, a.change_weight, a.sigreg_weight, dist,
                    )
                    if roll_loss is not None:
                        roll_w = 0.5 * min(1.0, (step + 1) / max(1, a.warmup))
                        loss = (1.0 - roll_w) * loss + roll_w * roll_loss
                if a.mask_weight:
                    lab = torch.gather(seglab, 1, ctx)
                    e = F.normalize(head(z.float()), dim=-1)
                    slot = ctx // enc.tokens_per_slot if a.mask_negatives != "clip" else None
                    mask_loss = supcon(e, lab, a.mask_tau, a.mask_tokens, slot=slot,
                                       negatives="slot" if a.mask_negatives == "slot" else "clean",
                                       sample_mode=a.mask_sample)
                    if mask_loss is not None:
                        loss = loss + a.mask_weight * mask_loss
                resid_loss = None
                resid_fg = None
                if a.resid_distill_weight > 0 and kind == "prefix" and step >= a.resid_start_step:
                    n_ctx_s = int(ctx.shape[1]) // enc.tokens_per_slot
                    pseudo_lab, resid_fg = compute_residual_pseudo_labels(
                        z, h, pred, enc, motor, n_ctx_s,
                        z_thresh=a.resid_z_thresh, cos_thresh=a.resid_cos_thresh,
                    )
                    e_res = F.normalize(head(z.float()), dim=-1)
                    resid_loss = supcon(e_res, pseudo_lab, a.mask_tau, a.mask_tokens,
                                        slot=ctx // enc.tokens_per_slot, negatives="slot", sample_mode="fg")
                    if resid_loss is not None:
                        loss = loss + a.resid_distill_weight * resid_loss
                slot_loss = None
                slot_sc_loss = None
                slot_fg = None
                if slot_head is not None and kind == "prefix":
                    n_ctx_s = int(ctx.shape[1]) // enc.tokens_per_slot
                    G_s = enc.tokens_per_slot
                    z_sl = z.view(B, n_ctx_s, G_s, enc.dim)
                    h_sl = h.view(B, enc.slots, G_s, enc.dim)[:, :n_ctx_s]
                    slot_loss, dec_masks, _ = slot_head(z_sl, h_sl, motor=motor)
                    loss = loss + a.slot_weight * slot_loss
                    if a.slot_supcon_weight > 0 and step >= a.slot_supcon_start:
                        s_lab, slot_fg = slot_masks_to_pseudo_labels(dec_masks)
                        e_sl = F.normalize(head(z.float()), dim=-1)
                        slot_sc_loss = supcon(e_sl, s_lab, a.mask_tau, a.mask_tokens,
                                              slot=ctx // G_s, negatives="slot", sample_mode="fg")
                        if slot_sc_loss is not None:
                            loss = loss + a.slot_supcon_weight * slot_sc_loss
                ls_loss = None
                ls_fg = None
                ls_ncls = None
                if a.ls_weight > 0 and step >= a.ls_start:
                    if ls_teacher_fn is not None:
                        with torch.no_grad():
                            h_ls = ls_teacher_fn(x).float()
                    else:
                        h_ls = h_raw
                    ls_all, ls_fg, ls_ncls = compute_ls_pseudo_labels(
                        h_ls, rank=a.ls_rank, z_mad=a.ls_z_mad,
                        min_fg=a.ls_min_fg, max_fg=a.ls_max_fg, cos_thr=a.ls_cos_thr,
                        max_clusters=a.ls_max_clusters,
                        grid=enc.grid if a.ls_r0 > 0 else 0, r0=a.ls_r0, v_t=a.ls_vt,
                        ignore_margin=a.ls_margin_ignore,
                    )
                    ls_lab = torch.gather(ls_all, 1, ctx)
                    e_ls = F.normalize(head(z.float()), dim=-1)
                    ls_slot = ctx // enc.tokens_per_slot if a.ls_negatives != "clip" else None
                    ls_loss = supcon(e_ls, ls_lab, a.mask_tau, a.mask_tokens,
                                     slot=ls_slot,
                                     negatives="slot" if a.ls_negatives == "slot" else "clean",
                                     sample_mode="fg")
                    if ls_loss is not None:
                        ls_ramp = min(1.0, (step - a.ls_start + 1) / 1000.0)
                        loss = loss + (a.ls_weight * ls_ramp) * ls_loss
            if (not use_tpu or step < 5 or step % a.log_every == 0) and not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at step {step}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            m = a.ema[0] + (a.ema[1] - a.ema[0]) * step / a.steps
            with torch.no_grad():
                if _use_foreach:
                    try:
                        torch._foreach_mul_(list(tgt.parameters()), m)
                        torch._foreach_add_(list(tgt.parameters()), list(enc.parameters()), alpha=1 - m)
                    except (RuntimeError, NotImplementedError):
                        _use_foreach = False
                        for pt, pe in zip(tgt.parameters(), enc.parameters()):
                            pt.mul_(m).add_(pe, alpha=1 - m)
                else:
                    for pt, pe in zip(tgt.parameters(), enc.parameters()):
                        pt.mul_(m).add_(pe, alpha=1 - m)
        step += 1
        _f = (lambda x: x.detach().float() if torch.is_tensor(x) else float(x)) if use_tpu else (
            lambda x: float(x.detach()) if torch.is_tensor(x) else float(x)
        )
        extra = ((f"pool_{kind}", _f(pool_loss)),) if a.pool_weight else ()
        if sigreg_main is not None:
            extra += (("sigreg_main", _f(sigreg_main)),)
        if resid_fg is not None:
            extra += (("resid_fg", _f(resid_fg)),)
        if resid_loss is not None:
            extra += (("resid_loss", _f(resid_loss)),)
        if slot_loss is not None:
            extra += (("slot_loss", _f(slot_loss)),)
        if slot_fg is not None:
            extra += (("slot_fg", _f(slot_fg)),)
        if slot_sc_loss is not None:
            extra += (("slot_sc_loss", _f(slot_sc_loss)),)
        if ls_fg is not None:
            extra += (("ls_fg", _f(ls_fg)),)
        if ls_ncls is not None:
            extra += (("ls_ncls", _f(ls_ncls)),)
        if ls_loss is not None:
            extra += (("ls_loss", _f(ls_loss)),)
        if roll_loss is not None:
            extra += (("roll_loss", _f(roll_loss)),)
        if changed_frac is not None:
            extra += (("changed_frac", changed_frac),)
        if a.mask_weight:
            extra += (("mask_skipped", float(mask_loss is None)),)
            if mask_loss is not None:
                extra += ((f"mask_loss_{kind}", _f(mask_loss)),)
        for k, v in ((f"loss_{kind}", _f(tok_loss)), *extra, ("gnorm", _f(gn)),
                     ("tgt_std", _f(h.std(0).mean())), ("pred_std", _f(p.std(0).mean()))):
            acc.setdefault(k, []).append(v)
        if step % a.log_every == 0:
            now = time.monotonic()
            def _mean_val(vals):
                if all(torch.is_tensor(x) for x in vals):
                    return float(torch.stack(vals).mean().cpu().item())
                return sum(float(x.cpu().item()) if torch.is_tensor(x) else float(x) for x in vals) / len(vals)
            rec = {"step": step, "lr": lr_at(step), "clips_per_s": round(a.log_every * B / (now - t_last), 1),
                   **{k: _mean_val(v) for k, v in acc.items()}, "guard": guard.summary(),
                   "max_mem_gb": max_memory_gb(dev)}
            t_last, acc = now, {}
            logf.write(json.dumps(rec) + "\n"); logf.flush()
            print(f"[train] {json.dumps(rec)}", flush=True)  # every log: cloudrun reads progress from stdout
        if a.placement_data and step in placement_steps:
            placement_eval()
        if step % a.eval_every == 0 or step == a.steps:
            do_eval()
        if step % a.ckpt_every == 0 or step % a.eval_every == 0 or step == a.steps:
            save_ckpt()
    faulthandler.cancel_dump_traceback_later()
    print(f"[train] finished at step {step}", flush=True)


if __name__ == "__main__":
    main()
