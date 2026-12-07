"""Training & evaluation loop for Phase 2 v3 SAVi-JEPA (vision-only, zero renderer labels).

Evaluates live on v4b_probe every --eval-every steps:
  - Pixel-level 64x64 FG-ARI (against exact renderer segmentation downsampled to 64x64)
  - Token-level 16x16 FG-ARI, distance-matched grouping AUC, color-hard grouping AUC, moved identity
  - Voronoi fixed-position agreement (checks whether slots track objects vs static tiles)
  - Reveal-locked twin surprise on held-out triples (both add and delete) using SlotDynamics rollout!
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import faulthandler
import glob
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from jepaeval.guard import ComputeGuard
from jepaeval.twins import _screen_times, reveal_on_triples
from jepaeval.vjepa import _SurpriseBase

from .data import PossibleClips, downsample, heldout_res, token_seg
from .evaluate import count_probes
from .savi_jepa import SAViJEPA, savi_diagnostics
from .slot_eval import fg_ari
from .slot_model import slot_diversity_loss
from .train import latest_ckpt, write_ckpt

FPS = 4.0


class SAViTrainedSurprise(_SurpriseBase):
    """Wraps SAViJEPA in the Phase 1 reveal-locked surprise & count-probe interface."""

    def __init__(self, model: SAViJEPA, guard, precision: str = "bf16", device: str = "cuda"):
        self._setup(device, precision, guard, window_batch=16)
        self.model = model
        self.res = 128
        self.grid = 16
        self.tubelet = model.frame_stride  # 2 frames per SAVi step

    def preprocess(self, frames: np.ndarray) -> torch.Tensor:
        """Channel-first uint8 [3, T, H, W] matching _SurpriseBase's T = video.shape[1] contract."""
        return torch.from_numpy(frames).permute(3, 0, 1, 2).to(self.device)

    def _pred_tgt(self, x: torch.Tensor, c: int) -> tuple[torch.Tensor, torch.Tensor]:
        # x: uint8 [B, 3, T, H, W], c: context frame count (multiple of frame_stride)
        u8 = x.permute(0, 2, 3, 4, 1)  # [B, T, H, W, 3]
        inp, _ = self.model.prepare_frames(u8, self.model.frame_stride)  # [B, S, 6, 64, 64]
        n_ctx = max(1, c // self.model.frame_stride)
        n_fut = inp.shape[1] - n_ctx
        out = self.model.predict_future(inp[:, :n_ctx], n_fut)
        B = x.shape[0]
        pred = F.avg_pool2d(out["fut_recon"].float().reshape(B * n_fut, 6, 64, 64), 4).reshape(B, n_fut, 6, 256)
        tgt = F.avg_pool2d(inp[:, n_ctx:].float().reshape(B * n_fut, 6, 64, 64), 4).reshape(B, n_fut, 6, 256)
        return pred.permute(0, 1, 3, 2).reshape(B, -1, 6), tgt.permute(0, 1, 3, 2).reshape(B, -1, 6)

    @torch.no_grad()
    def reveal_features(self, frames: np.ndarray, ep: dict) -> dict[str, np.ndarray]:
        u8 = torch.from_numpy(frames).unsqueeze(0).to(self.device)  # [1, T, H, W, 3]
        inp, _ = self.model.prepare_frames(u8, self.model.frame_stride)
        S = inp.shape[1]
        tb = self.model.frame_stride
        t0, t1 = _screen_times(ep)
        n_ctx = max(1, min(S - 1, int(t0 * FPS) // tb))
        f_end = int(np.ceil(t1 * FPS))
        n_fut = S - n_ctx
        first = next((j for j in range(n_fut) if (n_ctx + j) * tb >= f_end), max(0, n_fut - 1))

        ac_dev = "cuda" if self.device.startswith("cuda") else "cpu"
        use_ac = self.autocast is not None and ac_dev == "cuda"
        with self.guard, torch.autocast(ac_dev, dtype=self.autocast or torch.float16, enabled=use_ac):
            full = self.model.forward_video(inp)
            pred = self.model.predict_future(inp[:, :n_ctx], n_fut)
        # Pool slot vectors across slots (order-invariant sum/mean of slot representations!)
        start = full["slots"][0, 0].float().mean(0)
        post_true = full["slots"][0, n_ctx + first:].float().mean(dim=(0, 1))
        post_pred = pred["pred_slots"][0, first:].float().mean(dim=(0, 1))
        return {
            "start": start.cpu().numpy(),
            "post_true": post_true.cpu().numpy(),
            "post_pred": post_pred.cpu().numpy(),
        }


@torch.no_grad()
def evaluate_savi_binding(
    model: SAViJEPA,
    data: str,
    n_clips: int = 100,
    device: str = "cpu",
    gap_steps: int = 8,
    pairs_per_slot: int = 300,
) -> dict[str, float]:
    """Evaluate unsupervised object discovery on v4b_probe:
      - fg_ari_64: pixel-level FG-ARI at 64x64 against renderer segmentation
      - fg_ari_16: 16x16 token-grid FG-ARI (matches Phase 1 token_seg)
      - grouping_auc / grouping_hard_auc / identity_all / identity_moved (on alpha-projected slot tokens!)
      - voronoi_agree: cross-clip fixed-position slot agreement (low = true object tracking)
    """
    import webdataset as wds
    from jepagen.shards import load_sample

    was_training = model.training
    model.eval()

    fs = model.frame_stride
    G = 16
    yy, xx = np.divmod(np.arange(G * G), G)
    dist_bins = (1, 2, 3, 5, 9, 99)
    rng = np.random.default_rng(0)

    aris_64, aris_16, ents, actives, last_maps = [], [], [], [], []
    pair_sims, pair_same, pair_dist, pair_cdiff = [], [], [], []
    id_hits, id_moved = [], []
    mse_fg, mse_bg = [], []

    shards = sorted(glob.glob(os.path.join(data, "train", "possible", "*.tar")))
    if not shards:
        raise FileNotFoundError(f"no shards under {data}/train/possible")

    n = 0
    for s in wds.WebDataset(shards, shardshuffle=False, empty_check=False):
        _ep, frames, seg, _state = load_sample(s)
        u8 = torch.from_numpy(frames)[None].to(device)
        inp, _ = model.prepare_frames(u8, fs)  # [1, S, 6, 64, 64]
        out = model.forward_video(inp)
        slots = out["slots"][0].float()       # [S, K, D]
        alpha64 = out["alpha"][0].float()     # [S, K, 64, 64]
        recon = out["recon"][0].float()       # [S, 6, 64, 64]
        S, K = slots.shape[0], slots.shape[1]

        diag = savi_diagnostics(out["alpha"])
        ents.append(diag["alpha_entropy"])
        actives.append(diag["active_slots"])

        # Exact 64x64 ground-truth object seg (nearest-neighbor downsample of renderer seg, objects 1..250)
        seg_sub = seg[::fs]  # [S, H, W]
        seg64 = F.interpolate(
            torch.from_numpy(seg_sub).float().unsqueeze(1), size=(64, 64), mode="nearest"
        ).squeeze(1).long().numpy()
        seg64 = np.where((seg64 >= 1) & (seg64 <= 250), seg64, 0)

        alpha64_np = alpha64.cpu().numpy()
        last_maps.append(alpha64_np[-1].argmax(axis=0).reshape(-1))
        err_rgb = (recon[:, :3] - inp[0, :, :3].float()).pow(2).mean(dim=1).cpu().numpy()  # [S, 64, 64]
        fg64 = seg64 > 0
        if fg64.any():
            mse_fg.append(float(err_rgb[fg64].mean()))
        mse_bg.append(float(err_rgb[~fg64].mean()))

        for sl in range(S):
            a64 = fg_ari(alpha64_np[sl].reshape(K, -1), seg64[sl].reshape(-1))
            if not math.isnan(a64):
                aris_64.append(a64)

        # Downsample alpha64 -> 16x16 to score on exact Phase 1 16x16 token_seg & object_sense metrics
        alpha16 = F.avg_pool2d(alpha64, 4).reshape(S, K, G * G)  # [S, K, 256]
        alpha16 = alpha16 / alpha16.sum(dim=1, keepdim=True).clamp(min=1e-6)
        h_slot = torch.einsum("skp,skd->spd", alpha16, slots)  # [S, 256, D]
        toks = F.normalize(h_slot, dim=-1).cpu().numpy()
        alpha16_np = alpha16.cpu().numpy()

        # Match Phase 1 8-slot token_seg by taking every 2nd SAVi step (aligned with 4-frame tubelets)
        fr128 = downsample(frames, 128)
        lab8 = token_seg(seg, 128, 8, 4).reshape(8, G * G).astype(int)
        col8 = fr128.reshape(8, 4, G, 8, G, 8, 3).mean((1, 3, 5)).reshape(8, G * G, 3)
        # SAVi step 2*t + 1 corresponds to the middle of 4-frame tubelet t
        step_idx = [min(S - 1, 2 * t + 1) for t in range(8)]

        for t, si in enumerate(step_idx):
            a16 = fg_ari(alpha16_np[si], lab8[t])
            if not math.isnan(a16):
                aris_16.append(a16)
            idx = np.flatnonzero(lab8[t] > 0)
            if len(idx) < 2:
                continue
            ii, jj = np.triu_indices(len(idx), 1)
            if len(ii) > pairs_per_slot:
                k = rng.choice(len(ii), pairs_per_slot, replace=False)
                ii, jj = ii[k], jj[k]
            ti, tj = idx[ii], idx[jj]
            same = lab8[t, ti] == lab8[t, tj]
            dist = np.maximum(np.abs(yy[ti] - yy[tj]), np.abs(xx[ti] - xx[tj]))
            ocol = {o: col8[t, lab8[t] == o].mean(0) for o in np.unique(lab8[t, idx])}
            cdiff = np.array([np.linalg.norm(ocol[lab8[t, p]] - ocol[lab8[t, q]]) for p, q in zip(ti, tj)])
            pair_sims.append((toks[si, ti] * toks[si, tj]).sum(-1))
            pair_same.append(same)
            pair_dist.append(dist)
            pair_cdiff.append(cdiff)

        # Moved identity across gap = 4 tubelets (= 8 SAVi steps, 4 seconds — identical to object_sense.py!)
        for t in range(4):
            si0, si1 = step_idx[t], step_idx[t + 4]
            objs = [
                o for o in np.unique(lab8[t])
                if o > 0 and (lab8[t] == o).sum() >= 2 and (lab8[t + 4] == o).sum() >= 2
            ]
            if len(objs) < 2:
                continue
            c0 = np.array([[yy[lab8[t] == o].mean(), xx[lab8[t] == o].mean()] for o in objs])
            c1 = np.array([[yy[lab8[t + 4] == o].mean(), xx[lab8[t + 4] == o].mean()] for o in objs])
            moved = np.abs(c1 - c0).max(1) >= 2
            m0 = np.stack([toks[si0, lab8[t] == o].mean(0) for o in objs])
            m1 = np.stack([toks[si1, lab8[t + 4] == o].mean(0) for o in objs])
            id_hits.append((m0 @ m1.T).argmax(1) == np.arange(len(objs)))
            id_moved.append(moved)

        n += 1
        if n >= n_clips:
            break

    if was_training:
        model.train()

    def _mauc(sim: np.ndarray, same: np.ndarray, dist: np.ndarray) -> float:
        tot, wt = 0.0, 0.0
        for lo, hi in zip(dist_bins[:-1], dist_bins[1:]):
            k = (dist >= lo) & (dist < hi)
            sp, sn = sim[k & same], sim[k & ~same]
            if len(sp) == 0 or len(sn) == 0:
                continue
            sn = np.sort(sn)
            li = np.searchsorted(sn, sp, "left")
            ri = np.searchsorted(sn, sp, "right")
            a = float((li + 0.5 * (ri - li)).sum()) / (len(sp) * len(sn))
            tot += a * (len(sp) + len(sn))
            wt += len(sp) + len(sn)
        return tot / wt if wt else float("nan")

    sims, same, dist, cdiff = map(np.concatenate, (pair_sims, pair_same, pair_dist, pair_cdiff))
    hk = same | (cdiff <= float(np.percentile(cdiff[~same], 25)))
    hits = np.concatenate(id_hits) if id_hits else np.array([], dtype=bool)
    mov = np.concatenate(id_moved) if id_moved else np.array([], dtype=bool)
    am = np.stack(last_maps)
    vor = float(np.mean([np.bincount(am[:, p], minlength=model.n_obj_slots).max() / len(am) for p in range(am.shape[1])]))

    return {
        "n_clips": n,
        "fg_ari_64": float(np.mean(aris_64)) if aris_64 else float("nan"),
        "fg_ari_16": float(np.mean(aris_16)) if aris_16 else float("nan"),
        "grouping_auc": _mauc(sims, same, dist),
        "grouping_hard_auc": _mauc(sims[hk], same[hk], dist[hk]),
        "identity_all": float(hits.mean() * 100) if len(hits) else float("nan"),
        "identity_moved": float(hits[mov].mean() * 100) if mov.any() else float("nan"),
        "voronoi_agree": vor,
        "mse_fg": float(np.mean(mse_fg)) if mse_fg else float("nan"),
        "mse_bg": float(np.mean(mse_bg)) if mse_bg else float("nan"),
        "alpha_entropy": float(np.mean(ents)),
        "active_slots": float(np.mean(actives)),
    }


def compute_savi_jepa_losses(
    model: SAViJEPA,
    tgt_model: SAViJEPA,
    clips_u8: torch.Tensor,
    ctx_steps: int,
    *,
    flow_weight: float = 4.0,
    salience_weight: float = 15.0,
    fut_recon_weight: float = 1.0,
    fut_slot_weight: float = 0.5,
    div_weight: float = 0.02,
    dec_steps: int = 4,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Vision-only SAVi-JEPA loss with temporal decoder subsampling (~3x speedup, full 16-step recurrent tracking):
      1. 64x64 RGB + temporal-delta reconstruction on `dec_steps` sampled steps (salience-weighted)
      2. Autoregressive SlotDynamics future rollout matching EMA target slots across ALL future steps
      3. Future 64x64 RGB + temporal-delta prediction on up to `dec_steps` future steps (incl. final reveal step)
      4. Gentle slot diversity regularizer
    """
    inp, salience = model.prepare_frames(clips_u8, model.frame_stride)  # [B, S, 6, 64, 64], [B, S, 64, 64]
    B, S = inp.shape[0], inp.shape[1]
    n_fut = S - ctx_steps
    init_noise = torch.randn(B, model.n_obj_slots, model.slot_dim, device=inp.device, dtype=torch.float32)

    # Full-clip online slot discovery (all S=16 steps tracked smoothly)
    slots, _attn = model.encode_slots(inp, init_noise=init_noise)

    # Decode `dec_steps` sampled time steps (always include one early and one late step) for 3x faster broadcast conv
    n_dec = min(S, dec_steps)
    dec_idx = torch.randperm(S, device=inp.device)[:n_dec].sort().values
    recon, alpha = model.decoder(slots[:, dec_idx])  # [B, n_dec, 6, 64, 64]
    inp_dec = inp[:, dec_idx]
    sal_dec = salience[:, dec_idx]

    ch_w = inp.new_tensor([1.0, 1.0, 1.0, flow_weight, flow_weight, flow_weight]).view(1, 1, 6, 1, 1)
    per_pix = ((recon.float() - inp_dec.float()).pow(2) * ch_w).mean(dim=2)  # [B, n_dec, 64, 64]
    w_sal = 1.0 + salience_weight * sal_dec.float()
    l_recon = (per_pix * w_sal).sum() / w_sal.sum()

    # EMA target slots for JEPA future dynamics (same init_noise -> aligned slot indices)
    with torch.no_grad():
        tgt_slots, _ = tgt_model.encode_slots(inp, init_noise=init_noise)
        tgt_fut_slots = F.layer_norm(tgt_slots[:, ctx_steps:].float(), (model.slot_dim,))

    # Autoregressive rollout from context slot state at ctx_steps - 1 (no future frames!)
    pred_slots = model.rollout(slots[:, ctx_steps - 1], n_fut)
    pred_slots_n = F.layer_norm(pred_slots.float(), (model.slot_dim,))
    l_fut_slot = F.smooth_l1_loss(pred_slots_n, tgt_fut_slots)

    # Future decoded RGB+delta prediction on up to `dec_steps` future steps (always include the last step!)
    if n_fut > dec_steps:
        f_idx = torch.cat([
            torch.randperm(n_fut - 1, device=inp.device)[: dec_steps - 1],
            torch.tensor([n_fut - 1], device=inp.device),
        ]).sort().values
    else:
        f_idx = torch.arange(n_fut, device=inp.device)
    fut_recon, _fut_alpha = model.decoder(pred_slots[:, f_idx])
    inp_fut = inp[:, ctx_steps:][:, f_idx]
    per_fut = ((fut_recon.float() - inp_fut.float()).pow(2) * ch_w).mean(dim=2)
    changed = (inp_fut[:, :, :3] - inp[:, ctx_steps - 1 : ctx_steps, :3]).abs().amax(dim=2) > (20.0 / 255.0)
    w_fut = 1.0 + salience_weight * changed.float()
    l_fut_recon = (per_fut * w_fut).sum() / w_fut.sum()

    l_div = slot_diversity_loss(slots, margin=0.3)

    total = l_recon + fut_recon_weight * l_fut_recon + fut_slot_weight * l_fut_slot + div_weight * l_div

    diag = savi_diagnostics(alpha.detach())
    rgb_mse = float((recon.detach().float()[:, :, :3] - inp_dec.float()[:, :, :3]).pow(2).mean().item())
    metrics = {
        "loss": float(total.item()),
        "l_recon": float(l_recon.item()),
        "l_fut_recon": float(l_fut_recon.item()),
        "l_fut_slot": float(l_fut_slot.item()),
        "l_div": float(l_div.item()),
        "rgb_mse": rgb_mse,
        **diag,
    }
    return total, metrics


def main():
    ap = argparse.ArgumentParser(prog="jepatrain.savi_train")
    ap.add_argument("--data", required=True)
    ap.add_argument("--heldout", required=True)
    ap.add_argument("--probe-data", default=None)
    ap.add_argument("--probe-clips", type=int, default=100)
    ap.add_argument("--res", type=int, default=128)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=1500)
    ap.add_argument("--ema", type=float, nargs=2, default=(0.996, 1.0))
    ap.add_argument("--n-obj-slots", type=int, default=10)
    ap.add_argument("--slot-dim", type=int, default=64)
    ap.add_argument("--enc-dim", type=int, default=64)
    ap.add_argument("--dec-dim", type=int, default=64)
    ap.add_argument("--dyn-depth", type=int, default=2)
    ap.add_argument("--frame-stride", type=int, default=2)
    ap.add_argument("--flow-weight", type=float, default=4.0)
    ap.add_argument("--salience-weight", type=float, default=15.0)
    ap.add_argument("--fut-recon-weight", type=float, default=1.0)
    ap.add_argument("--fut-slot-weight", type=float, default=0.5)
    ap.add_argument("--div-weight", type=float, default=0.02)
    ap.add_argument("--dec-steps", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=5000)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--duty", type=float, default=0.5)
    ap.add_argument("--power-ceiling", type=float, default=200.0)
    ap.add_argument("--temp-ceiling", type=float, default=83.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ckpt-every", type=int, default=2500)
    ap.add_argument("--keep-ckpts", type=int, default=2)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--auto-resume", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--hang-timeout", type=float, default=900)
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    dev = a.device
    use_cuda = dev.startswith("cuda") and torch.cuda.is_available()
    guard = (
        ComputeGuard(duty=a.duty, temp_ceiling_c=a.temp_ceiling, power_ceiling_w=a.power_ceiling)
        if use_cuda
        else contextlib.nullcontext()
    )

    model = SAViJEPA(
        n_obj_slots=a.n_obj_slots,
        slot_dim=a.slot_dim,
        enc_dim=a.enc_dim,
        dec_dim=a.dec_dim,
        dyn_depth=a.dyn_depth,
        dyn_heads=max(1, a.slot_dim // 16),
        frame_stride=a.frame_stride,
    ).to(dev)
    tgt_model = copy.deepcopy(model).requires_grad_(False)

    params = list(model.parameters())
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.wd, betas=(0.9, 0.95))

    step = 0
    ck_path = latest_ckpt(a.out)
    if a.resume and ck_path is None:
        raise FileNotFoundError(f"--resume: no ckpt_*.pt in {a.out}")
    if (a.resume or a.auto_resume) and ck_path is not None:
        ck = torch.load(ck_path, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        tgt_model.load_state_dict(ck["tgt_model"])
        opt.load_state_dict(ck["opt"])
        step = ck["step"]
        rng.setstate(ck["rng"])
        print(f"[savi_train] resumed from {ck_path} at step {step}", flush=True)

    with open(os.path.join(a.out, "args.json"), "w") as f:
        json.dump(vars(a), f, indent=1)
    n_params = sum(p.numel() for p in params)
    print(
        f"[savi_train] SAViJEPA {n_params / 1e6:.2f}M params | K={a.n_obj_slots} slots x {a.slot_dim}d | "
        f"stride={a.frame_stride} (64x64 RGB+delta)",
        flush=True,
    )

    with open(a.heldout + ".ids.json") as f:
        exclude = set(json.load(f))
    loader = torch.utils.data.DataLoader(
        PossibleClips(a.data, exclude, a.res, seed=a.seed + step),
        batch_size=a.batch,
        num_workers=a.workers,
        pin_memory=use_cuda,
        persistent_workers=a.workers > 0,
        prefetch_factor=4 if a.workers > 0 else None,
    )
    it = iter(loader)

    triples = torch.load(a.heldout, weights_only=False)
    if {t["seed_id"] for t in triples} != exclude:
        raise RuntimeError("held-out ids file does not match held-out triples")
    if heldout_res(triples) != a.res:
        raise ValueError(f"held-out set is {heldout_res(triples)} px but --res is {a.res}")

    sj = SAViTrainedSurprise(model, guard, precision="bf16" if use_cuda else "fp32", device=dev)
    logf = open(os.path.join(a.out, "log.jsonl"), "a")
    acc: dict[str, list[float]] = {}
    t_last = time.monotonic()

    def lr_at(s: int) -> float:
        if s < a.warmup:
            return a.lr * s / max(1, a.warmup)
        q = (s - a.warmup) / max(1, a.steps - a.warmup)
        return 1e-6 + (a.lr - 1e-6) * 0.5 * (1 + math.cos(math.pi * q))

    def ema_at(s: int) -> float:
        return a.ema[0] + (a.ema[1] - a.ema[0]) * (s / max(1, a.steps))

    def save_ckpt():
        state = {
            "model": model.state_dict(),
            "tgt_model": tgt_model.state_dict(),
            "opt": opt.state_dict(),
            "step": step,
            "rng": rng.getstate(),
        }
        write_ckpt(a.out, step, state, a.keep_ckpts)

    def arm(mult: float = 1.0):
        if a.hang_timeout:
            faulthandler.dump_traceback_later(a.hang_timeout * mult, exit=True)

    def do_eval():
        arm(3)
        t0 = time.monotonic()
        model.eval()
        r_rev = reveal_on_triples(triples[:1000], sj, FPS, log=lambda *_: None)
        probes = count_probes(sj, triples)
        torch.save(r_rev["raw"], os.path.join(a.out, f"eval_raw_{step:06d}.pt"))
        rec = {
            "eval_step": step,
            "reveal": r_rev["metrics"],
            "probes": probes,
            "eval_s": round(time.monotonic() - t0, 1),
        }
        if a.probe_data:
            rec["slot_binding"] = evaluate_savi_binding(
                model, a.probe_data, n_clips=a.probe_clips, device=dev
            )
        logf.write(json.dumps(rec) + "\n")
        logf.flush()
        rv = r_rev["metrics"]["post_reveal"]
        sb = rec.get("slot_binding")
        sb_str = (
            f" | FG-ARI64 {sb['fg_ari_64']:.3f} FG-ARI16 {sb['fg_ari_16']:.3f} "
            f"hardAUC {sb['grouping_hard_auc']:.3f} movID {sb['identity_moved']:.1f}% "
            f"vor {sb['voronoi_agree']:.2f} fgMSE {sb['mse_fg']:.4f}"
            if sb else ""
        )
        print(
            f"[eval {step}] imp>ctl {rv['imp>ctl']['acc']:.1f} add {rv['by']['imp=add']['imp>ctl']['acc']:.1f} "
            f"del {rv['by']['imp=delete']['imp>ctl']['acc']:.1f}{sb_str}",
            flush=True,
        )
        torch.save(
            {"model": model.state_dict(), "tgt_model": tgt_model.state_dict(), "step": step},
            os.path.join(a.out, f"weights_{step:06d}.pt"),
        )
        model.train()

    if step == 0:
        do_eval()

    model.train()
    while step < a.steps:
        arm()
        clips_u8 = next(it).to(dev, non_blocking=use_cuda)
        total_s = clips_u8.shape[1] // a.frame_stride
        ctx_steps = rng.randint(max(2, total_s // 4), total_s - 2)

        lr = lr_at(step + 1)
        for pg in opt.param_groups:
            pg["lr"] = lr

        with guard:
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
                loss, metrics = compute_savi_jepa_losses(
                    model,
                    tgt_model,
                    clips_u8,
                    ctx_steps,
                    flow_weight=a.flow_weight,
                    salience_weight=a.salience_weight,
                    fut_recon_weight=a.fut_recon_weight,
                    fut_slot_weight=a.fut_slot_weight,
                    div_weight=a.div_weight,
                    dec_steps=a.dec_steps,
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()

            m = ema_at(step + 1)
            with torch.no_grad():
                for ps, pt in zip(model.parameters(), tgt_model.parameters()):
                    pt.data.mul_(m).add_(ps.data, alpha=1.0 - m)

        step += 1
        for k, v in metrics.items():
            acc.setdefault(k, []).append(v)

        if step % a.log_every == 0 or step == a.steps:
            now = time.monotonic()
            dt = now - t_last
            t_last = now
            avg = {k: round(sum(v) / len(v), 4) for k, v in acc.items()}
            rec = {"step": step, "lr": round(lr, 6), "dt_s": round(dt, 2), **avg}
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
            print(f"[savi_train] {json.dumps(rec)}", flush=True)
            acc.clear()

        if step % a.ckpt_every == 0 or step % a.eval_every == 0 or step == a.steps:
            save_ckpt()
        if step == 2500 or step % a.eval_every == 0 or step == a.steps:
            do_eval()

    faulthandler.cancel_dump_traceback_later()
    logf.close()


if __name__ == "__main__":
    main()
