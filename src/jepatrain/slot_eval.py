"""Evaluation utilities for Slot-JEPA: FG-ARI, slot diagnostics, reveal-locked surprise, and object sense."""

from __future__ import annotations

import glob
import math
import os

import numpy as np
import torch
import torch.nn.functional as F

from jepaeval.twins import _screen_times
from jepaeval.vjepa import _SurpriseBase

from .data import downsample, token_seg
from .slot_model import SlotJEPA

FPS = 4.0


def fg_ari(pred_masks: np.ndarray | torch.Tensor, gt_seg: np.ndarray | torch.Tensor) -> float:
    """Foreground Adjusted Rand Index (FG-ARI) between soft/hard slot masks and renderer object IDs.

    pred_masks: [..., K, P] soft slot masks OR [..., P] integer slot assignments.
    gt_seg    : [..., P] integer renderer token labels (0 = background, >0 = object ID).
    Evaluated over foreground tokens (gt_seg > 0) across all leading dims pooled or per-clip.
    Returns NaN if fewer than 2 foreground tokens exist.
    """
    pm = pred_masks.detach().cpu().numpy() if isinstance(pred_masks, torch.Tensor) else np.asarray(pred_masks)
    gt = gt_seg.detach().cpu().numpy() if isinstance(gt_seg, torch.Tensor) else np.asarray(gt_seg)
    if pm.ndim == gt.ndim + 1:
        pred_ids = pm.argmax(axis=-2).reshape(-1)
    elif pm.ndim == gt.ndim:
        pred_ids = pm.reshape(-1)
    else:
        raise ValueError(f"Incompatible shapes pred_masks={pm.shape}, gt_seg={gt.shape}")
    gt_ids = gt.reshape(-1)
    fg = gt_ids > 0
    if int(fg.sum()) < 2:
        return float("nan")
    pred_fg = pred_ids[fg]
    gt_fg = gt_ids[fg]

    # Exact ARI without sklearn dependency overhead
    _, g_inv = np.unique(gt_fg, return_inverse=True)
    _, p_inv = np.unique(pred_fg, return_inverse=True)
    n_g, n_p = int(g_inv.max()) + 1, int(p_inv.max()) + 1
    n = len(gt_fg)
    if n_g == 1 and n_p == 1:
        return 1.0
    if n_g == 1 or n_p == 1:
        return 0.0

    cont = np.zeros((n_g, n_p), dtype=np.int64)
    np.add.at(cont, (g_inv, p_inv), 1)
    comb2 = lambda x: x * (x - 1) / 2.0  # noqa: E731
    sum_comb = float(comb2(cont).sum())
    sum_g = float(comb2(cont.sum(axis=1)).sum())
    sum_p = float(comb2(cont.sum(axis=0)).sum())
    total = float(comb2(n))
    expected = sum_g * sum_p / total
    max_idx = 0.5 * (sum_g + sum_p)
    denom = max_idx - expected
    if abs(denom) < 1e-12:
        return 1.0 if abs(sum_comb - expected) < 1e-12 else 0.0
    return float((sum_comb - expected) / denom)


def slot_diagnostics(attn: torch.Tensor, active_thresh: float = 0.25) -> dict[str, float]:
    """Compute normalized slot-assignment entropy and mean active slot count per step."""
    # attn: [B, S, K, P], sum_k attn == 1
    p = attn.float().clamp(min=1e-8)
    K = p.shape[2]
    ent = -(p * p.log()).sum(dim=2) / math.log(max(2, K))  # [B, S, P] in [0, 1]
    peak = p.amax(dim=-1)  # [B, S, K]
    active = (peak > active_thresh).float().sum(dim=-1)  # [B, S]
    return {
        "attn_entropy": float(ent.mean().item()),
        "active_slots": float(active.mean().item()),
    }


class SlotTrainedSurprise(_SurpriseBase):
    """Wraps a SlotJEPA (online model + EMA target encoder) in the jepaeval/jepatrain surprise interface."""

    def __init__(self, model: SlotJEPA, tgt_enc, guard, precision: str = "bf16", device: str = "cuda"):
        self._setup(device, precision, guard, window_batch=16)
        self.model = model
        self.enc = model  # so evaluate_all's sj.enc.eval()/train() toggles the full SlotJEPA module
        self.tgt = tgt_enc
        self.pred = model.dynamics
        self.res, self.grid, self.tubelet = model.enc.img, model.enc.grid, model.enc.tubelet

    def _pred_tgt(self, x: torch.Tensor, c: int) -> tuple[torch.Tensor, torch.Tensor]:
        B, T = x.shape[0], x.shape[2]
        n_ctx_steps = c // self.tubelet
        n_fut_steps = (T - c) // self.tubelet
        h_all = self.tgt(x).float()  # [B, S, G*G, D]
        h_fut = F.layer_norm(h_all[:, n_ctx_steps:], (h_all.size(-1),))
        out = self.model.predict_future(x[:, :, :c], n_fut_steps)
        p_fut = out["fut_tokens"].float()
        return p_fut.reshape(B, -1, p_fut.size(-1)), h_fut.reshape(B, -1, h_fut.size(-1))

    @torch.no_grad()
    def reveal_features(self, frames: np.ndarray, ep: dict) -> dict[str, np.ndarray]:
        """Same contract as jepatrain.evaluate.TrainedSurprise.reveal_features for count_probes."""
        x = self.preprocess(frames).unsqueeze(0)
        tb, T = self.tubelet, x.shape[2]
        t0, t1 = _screen_times(ep)
        ctx = int(t0 * FPS) // tb * tb
        f_end = int(np.ceil(t1 * FPS))
        n_ctx_steps = ctx // tb
        n_fut_steps = (T - ctx) // tb
        first = next(j for j in range(n_fut_steps) if ctx + tb * (j + 1) - 1 >= f_end)

        ac_dev = "cuda" if self.device.startswith("cuda") else "cpu"
        use_ac = self.autocast is not None and ac_dev == "cuda"
        with self.guard, torch.autocast(ac_dev, dtype=self.autocast or torch.float16, enabled=use_ac):
            start = self.model.enc(x[:, :, :tb]).float().mean(dim=(1, 2))
            h_all = self.tgt(x).float()
            h_all = F.layer_norm(h_all, (h_all.size(-1),))
            pred_out = self.model.predict_future(x[:, :, :ctx], n_fut_steps)
            p_fut = pred_out["fut_tokens"].float()

        post_true = h_all[:, n_ctx_steps + first:].mean(dim=(1, 2))
        post_pred = p_fut[:, first:].mean(dim=(1, 2))
        return {
            "start": start[0].cpu().numpy(),
            "post_true": post_true[0].cpu().numpy(),
            "post_pred": post_pred[0].cpu().numpy(),
        }


@torch.no_grad()
def evaluate_slot_binding(
    model: SlotJEPA,
    data: str,
    n_clips: int = 100,
    res: int = 128,
    device: str = "cpu",
    gap: int = 4,
    pairs_per_slot: int = 300,
) -> dict[str, float]:
    """Evaluate unsupervised slot object binding on probe shards (v4b_probe):
      - fg_ari_attn / fg_ari_alpha (mean over clips, per time-step foreground ARI)
      - grouping_auc / grouping_hard_auc (distance-matched cosine AUC on slot-projected tokens)
      - identity_moved (accuracy of matching moved objects >= 2 tokens across `gap` steps)
      - attn_entropy / active_slots
    """
    import webdataset as wds
    from jepagen.shards import load_sample
    from jepaeval.vjepa import IMAGENET_MEAN, IMAGENET_STD

    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1, 1)
    G, S, P, tb = model.enc.grid, model.enc.slots, model.enc.patch, model.enc.tubelet
    rng = np.random.default_rng(0)
    yy, xx = np.divmod(np.arange(G * G), G)
    dist_bins = (1, 2, 3, 5, 9, 99)

    was_training = model.training
    model.eval()

    aris_attn, aris_alpha, ents, actives, last_alpha_maps = [], [], [], [], []
    pair_sims, pair_same, pair_dist, pair_cdiff = [], [], [], []
    id_hits, id_moved = [], []

    shards = sorted(glob.glob(os.path.join(data, "train", "possible", "*.tar")))
    if not shards:
        raise FileNotFoundError(f"no shards under {data}/train/possible")

    n = 0
    for s in wds.WebDataset(shards, shardshuffle=False, empty_check=False):
        _ep, frames, seg, _state = load_sample(s)
        fr = downsample(frames, res)
        if fr.shape[0] != S * tb:
            raise ValueError(f"clip has {fr.shape[0]} frames, model expects {S * tb}")
        lab = token_seg(seg, res, P, tb).reshape(S, G * G).astype(int)
        col = fr.reshape(S, tb, G, P, G, P, 3).mean((1, 3, 5)).reshape(S, G * G, 3)

        x = (torch.from_numpy(fr)[None].to(device).permute(0, 4, 1, 2, 3).float() / 255.0 - mean) / std
        h_slot, attn, alpha = model.slot_token_features(x)
        diag = slot_diagnostics(attn)
        ents.append(diag["attn_entropy"])
        actives.append(diag["active_slots"])

        attn_np = attn[0].cpu().numpy()
        alpha_np = alpha[0].cpu().numpy()
        last_alpha_maps.append(alpha_np[-1].argmax(axis=0))
        for sl in range(S):
            a1 = fg_ari(attn_np[sl], lab[sl])
            a2 = fg_ari(alpha_np[sl], lab[sl])
            if not math.isnan(a1):
                aris_attn.append(a1)
            if not math.isnan(a2):
                aris_alpha.append(a2)

        toks = F.normalize(h_slot[0].float(), dim=-1).cpu().numpy()  # [S, G*G, D_slot]
        for sl in range(S):
            idx = np.flatnonzero(lab[sl] > 0)
            if len(idx) < 2:
                continue
            ii, jj = np.triu_indices(len(idx), 1)
            if len(ii) > pairs_per_slot:
                k = rng.choice(len(ii), pairs_per_slot, replace=False)
                ii, jj = ii[k], jj[k]
            ti, tj = idx[ii], idx[jj]
            same = lab[sl, ti] == lab[sl, tj]
            dist = np.maximum(np.abs(yy[ti] - yy[tj]), np.abs(xx[ti] - xx[tj]))
            ocol = {o: col[sl, lab[sl] == o].mean(0) for o in np.unique(lab[sl, idx])}
            cdiff = np.array([np.linalg.norm(ocol[lab[sl, p]] - ocol[lab[sl, q]]) for p, q in zip(ti, tj)])
            pair_sims.append((toks[sl, ti] * toks[sl, tj]).sum(-1))
            pair_same.append(same)
            pair_dist.append(dist)
            pair_cdiff.append(cdiff)

        for sl in range(S - gap):
            objs = [
                o for o in np.unique(lab[sl])
                if o > 0 and (lab[sl] == o).sum() >= 2 and (lab[sl + gap] == o).sum() >= 2
            ]
            if len(objs) < 2:
                continue
            c0 = np.array([[yy[lab[sl] == o].mean(), xx[lab[sl] == o].mean()] for o in objs])
            c1 = np.array([[yy[lab[sl + gap] == o].mean(), xx[lab[sl + gap] == o].mean()] for o in objs])
            moved = np.abs(c1 - c0).max(1) >= 2
            m0 = np.stack([toks[sl, lab[sl] == o].mean(0) for o in objs])
            m1 = np.stack([toks[sl + gap, lab[sl + gap] == o].mean(0) for o in objs])
            id_hits.append((m0 @ m1.T).argmax(1) == np.arange(len(objs)))
            id_moved.append(moved)

        n += 1
        if n >= n_clips:
            break

    if was_training:
        model.train()

    def _matched_auc(sim: np.ndarray, same: np.ndarray, dist: np.ndarray) -> float:
        tot, wt = 0.0, 0.0
        for lo, hi in zip(dist_bins[:-1], dist_bins[1:]):
            k = (dist >= lo) & (dist < hi)
            sp, sn = sim[k & same], sim[k & ~same]
            if len(sp) == 0 or len(sn) == 0:
                continue
            sn = np.sort(sn)
            l_idx = np.searchsorted(sn, sp, "left")
            r_idx = np.searchsorted(sn, sp, "right")
            a = float((l_idx + 0.5 * (r_idx - l_idx)).sum()) / (len(sp) * len(sn))
            nb = len(sp) + len(sn)
            tot += a * nb
            wt += nb
        return tot / wt if wt else float("nan")

    sims = np.concatenate(pair_sims)
    same = np.concatenate(pair_same)
    dist = np.concatenate(pair_dist)
    cdiff = np.concatenate(pair_cdiff)
    hard_thresh = float(np.percentile(cdiff[~same], 25)) if (~same).any() else 0.0
    hard_keep = same | (cdiff <= hard_thresh)

    hits = np.concatenate(id_hits) if id_hits else np.array([], dtype=bool)
    mov = np.concatenate(id_moved) if id_moved else np.array([], dtype=bool)
    voronoi = float("nan")
    if len(last_alpha_maps) >= 2:
        am = np.stack(last_alpha_maps)
        K_s = model.n_obj_slots
        voronoi = float(np.mean([np.bincount(am[:, p], minlength=K_s).max() / len(am) for p in range(am.shape[1])]))

    return {
        "n_clips": n,
        "fg_ari_attn": float(np.mean(aris_attn)) if aris_attn else float("nan"),
        "fg_ari_alpha": float(np.mean(aris_alpha)) if aris_alpha else float("nan"),
        "grouping_auc": _matched_auc(sims, same, dist),
        "grouping_hard_auc": _matched_auc(sims[hard_keep], same[hard_keep], dist[hard_keep]),
        "identity_all": float(hits.mean() * 100) if len(hits) else float("nan"),
        "identity_moved": float(hits[mov].mean() * 100) if mov.any() else float("nan"),
        "voronoi_agree": voronoi,
        "attn_entropy": float(np.mean(ents)),
        "active_slots": float(np.mean(actives)),
    }
