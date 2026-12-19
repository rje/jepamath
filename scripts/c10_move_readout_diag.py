"""C10-Move readout bottleneck diagnostic (Workstream D, Option 1).

Pure CPU diagnostic (NEVER calls torch.cuda.is_available(), torch.autocast('cuda'), or .backward())
to test whether Workstream D models (D0, D1, D5, D-Oracle) trailing `reader:pixel` (E4 = 0.583) is
caused by the 1x1 mean-pooled predictor readout or by a genuine representation gap.

Supports:
  --pixel-only : evaluate 4 pixel controls (full 9216-D, spatial mean 36-D, box mean 18-D, box mean+std 36-D)
                 plus motor_full (60-D).
  --run/--weights/--name : run ONE forward pass per scene on CPU and evaluate 8 readouts simultaneously:
                 1. pred_box_mean           (384-D)  exact reproduction of c10_move_score.py
                 2. pred_box_mean_std_max   (1152-D) [mean, std, max] over post-reveal box tokens
                 3. pred_box_sv             (402-D)  [mean, top-16 normed singular values, eff_rank, total_var]
                 4. pred_box_2x2            (1536-D) 2x2 quadrant pooling inside post-reveal box bbox
                 5. pred_box_slots_mean     (768-D)  mean per post-reveal slot (padded/truncated to 2 slots)
                 6. enc_ctx_box_mean        (384-D)  mean over enc context tokens inside moving box
                 7. enc_ctx_full_mean_std   (768-D)  [mean, std] over all enc context tokens
                 8. enc_ctx_full_grid       (3072-D) 2x2 spatial x 2 time-half pooling of all enc context tokens
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)

from c10_move_score import (  # noqa: E402
    TUBELET,
    _collect_feature_matrix,
    _load_split,
    load_c10_move_model,
    mask_hopper_moving,
    motor_feat,
)
from c10_score import ENDPOINTS, bootstrap, edges  # noqa: E402
from locate_surprise import MEAN, STD  # noqa: E402
from p1_count_probe import ridge_cv  # noqa: E402
from p2_controls import pixel_feat  # noqa: E402

MODEL_READOUTS = (
    "pred_box_mean",
    "pred_box_mean_std_max",
    "pred_box_sv",
    "pred_box_2x2",
    "pred_box_slots_mean",
    "enc_ctx_box_mean",
    "enc_ctx_full_mean_std",
    "enc_ctx_full_grid",
)

PIXEL_READOUTS = (
    "pixel_full_9216d",
    "pixel_spatial_mean_36d",
    "pixel_box_mean_18d",
    "pixel_box_mean_std_36d",
    "motor_full",
)


def pixel_spatial_mean_feat(masked: np.ndarray, ctx: int) -> np.ndarray:
    """Full-frame spatial mean RGB per 12 context time bins [n, 36]."""
    x = torch.from_numpy(masked[:, :ctx]).float() / 255.0
    x = F.adaptive_avg_pool3d(x.permute(0, 4, 1, 2, 3), (12, 1, 1))
    return x.reshape(x.shape[0], -1).numpy()


def _box_pixel_stats(masked: np.ndarray, box_slots: np.ndarray, ctx: int, patch: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Per-slot RGB mean [n, 18] and [mean, std] [n, 36] restricted to moving box tokens (6 slots max)."""
    n, _, H, W, _ = masked.shape
    n_ctx_s = ctx // TUBELET
    k = min(6, n_ctx_s)
    means = np.zeros((n, 6, 3), dtype=np.float32)
    stds = np.zeros((n, 6, 3), dtype=np.float32)
    for s in range(k):
        m_tok = box_slots[s].astype(bool)
        if not m_tok.any():
            m_tok = np.ones_like(m_tok, dtype=bool)
        # Upsample token mask [grid, grid] -> [H, W]
        m_px = np.repeat(np.repeat(m_tok, patch, axis=0), patch, axis=1)
        t0, t1 = s * TUBELET, (s + 1) * TUBELET
        vals = masked[:, t0:t1][:, :, m_px, :].astype(np.float32) / 255.0  # [n, T_s, n_px, 3]
        vals = vals.reshape(n, -1, 3)
        means[:, s] = vals.mean(axis=1)
        stds[:, s] = vals.std(axis=1)
    return means.reshape(n, -1), np.concatenate([means, stds], axis=2).reshape(n, -1)


def _singular_value_feats(tokens: torch.Tensor, top_k: int = 16) -> torch.Tensor:
    """Centered token matrix [n, M, D] -> [top_k normed SVs, effective_rank, total_var] [n, top_k + 2]."""
    n, m, _ = tokens.shape
    tc = tokens - tokens.mean(dim=1, keepdim=True)
    # torch.linalg.svdvals on CPU in float32 (no backward, no CUDA)
    svals = torch.linalg.svdvals(tc) / max(1.0, float(np.sqrt(m)))  # [n, min(m, D)]
    out = torch.zeros((n, top_k + 2), dtype=torch.float32)
    kk = min(top_k, svals.shape[1])
    out[:, :kk] = svals[:, :kk]
    s2 = svals.pow(2)
    tot = s2.sum(dim=1)
    p = s2 / tot.clamp(min=1e-12).unsqueeze(1)
    ent = -(p * p.clamp(min=1e-12).log()).sum(dim=1)
    out[:, top_k] = ent.exp()  # effective rank
    out[:, top_k + 1] = tot    # total variance
    return out


def _box_2x2_quadrant_mean(P_slots: torch.Tensor, box_slots: np.ndarray, s0: int, slots: int, grid: int) -> torch.Tensor:
    """2x2 spatial quadrant mean-pooling inside post-reveal box bbox per slot, averaged over post-reveal slots."""
    n, n_post, G, D = P_slots.shape
    acc = torch.zeros((n, 4, D), dtype=torch.float32)
    cnt = 0
    for s in range(s0, slots):
        p_s = P_slots[:, s - (slots - n_post)]  # [n, G, D]
        m = box_slots[s].astype(bool)
        if not m.any():
            m = np.ones((grid, grid), dtype=bool)
        rs, cs = np.where(m)
        r0, r1 = int(rs.min()), int(rs.max())
        c0, c1 = int(cs.min()), int(cs.max())
        rm = (r0 + r1 + 1) / 2.0
        cm = (c0 + c1 + 1) / 2.0
        slot_mean = p_s[:, np.flatnonzero(m.ravel())].mean(dim=1)  # [n, D]
        q_idx = 0
        for ri in range(2):
            for ci in range(2):
                qm = m.copy()
                r_coords, c_coords = np.meshgrid(np.arange(grid), np.arange(grid), indexing="ij")
                r_ok = (r_coords < rm) if ri == 0 else (r_coords >= rm)
                c_ok = (c_coords < cm) if ci == 0 else (c_coords >= cm)
                sel = np.flatnonzero((qm & r_ok & c_ok).ravel())
                if len(sel) == 0:
                    acc[:, q_idx] += slot_mean
                else:
                    acc[:, q_idx] += p_s[:, sel].mean(dim=1)
                q_idx += 1
        cnt += 1
    if cnt > 0:
        acc /= float(cnt)
    return acc.reshape(n, 4 * D)


@torch.no_grad()
def extract_all_model_readouts(
    masked: np.ndarray,
    motor: np.ndarray | None,
    ctx: int,
    first: int,
    box_slots: np.ndarray,
    enc,
    pred,
) -> dict[str, np.ndarray]:
    """Single CPU forward pass extracting all 8 readouts simultaneously."""
    xm = (torch.from_numpy(masked).permute(0, 4, 1, 2, 3).to(dtype=torch.float32) / 255.0 - MEAN) / STD
    grid = enc.grid
    G = grid * grid
    slots = xm.shape[2] // TUBELET
    n_ctx_s = ctx // TUBELET
    n_ctx, N = n_ctx_s * G, slots * G
    n = len(masked)
    D = enc.dim

    ctx_idx = torch.arange(n_ctx).unsqueeze(0).expand(n, -1)
    tgt_idx = torch.arange(n_ctx, N).unsqueeze(0).expand(n, -1)
    mot_t = None
    if getattr(pred, "motor_dim", 0) > 0 and motor is not None:
        mot_t = torch.from_numpy(motor).to(dtype=torch.float32)

    z = enc(xm[:, :, :ctx]).float()                           # [n, n_ctx, D]
    P = pred(z, ctx_idx, tgt_idx, motor=mot_t).float()        # [n, n_post * G, D]
    n_post = slots - n_ctx_s
    P_slots = P.view(n, n_post, G, D)

    # 1-3: post-reveal box token poolings
    s0 = n_ctx_s + first
    keep_parts = []
    slot_means = torch.zeros((n, 2, D), dtype=torch.float32)
    for i, s in enumerate(range(s0, slots)):
        tok = np.flatnonzero(box_slots[s].ravel())
        if len(tok) == 0:
            tok = np.arange(G)
        tok_t = torch.from_numpy(tok).to(dtype=torch.long)
        keep_parts.append(s * G + tok_t)
        if i < 2:
            slot_means[:, i] = P_slots[:, s - n_ctx_s][:, tok_t].mean(dim=1)
    keep = torch.cat(keep_parts)
    P_box = P[:, keep - n_ctx]                                # [n, M_box, D]

    p_mean = P_box.mean(dim=1)                                # [n, D]
    p_std = P_box.std(dim=1, unbiased=False)                  # [n, D]
    p_max = P_box.amax(dim=1)                                 # [n, D]
    p_sv = _singular_value_feats(P_box, top_k=16)             # [n, 18]
    p_2x2 = _box_2x2_quadrant_mean(P_slots, box_slots, s0, slots, grid)

    # 6-8: encoder context token readouts
    ctx_keep_parts = []
    for s in range(n_ctx_s):
        tok = np.flatnonzero(box_slots[s].ravel())
        if len(tok) == 0:
            tok = np.arange(G)
        ctx_keep_parts.append(torch.from_numpy(s * G + tok).to(dtype=torch.long))
    ctx_keep = torch.cat(ctx_keep_parts)
    enc_box_mean = z[:, ctx_keep].mean(dim=1)                 # [n, D]
    enc_full_mean = z.mean(dim=1)                             # [n, D]
    enc_full_std = z.std(dim=1, unbiased=False)               # [n, D]

    z_5d = z.view(n, n_ctx_s, grid, grid, D).permute(0, 4, 1, 2, 3)  # [n, D, n_ctx_s, grid, grid]
    enc_grid = F.adaptive_avg_pool3d(z_5d, (2, 2, 2)).reshape(n, -1)  # [n, 8 * D]

    return {
        "pred_box_mean": p_mean.numpy(),
        "pred_box_mean_std_max": torch.cat([p_mean, p_std, p_max], dim=1).numpy(),
        "pred_box_sv": torch.cat([p_mean, p_sv], dim=1).numpy(),
        "pred_box_2x2": p_2x2.numpy(),
        "pred_box_slots_mean": slot_means.reshape(n, 2 * D).numpy(),
        "enc_ctx_box_mean": enc_box_mean.numpy(),
        "enc_ctx_full_mean_std": torch.cat([enc_full_mean, enc_full_std], dim=1).numpy(),
        "enc_ctx_full_grid": enc_grid.numpy(),
    }


def _collect_multi(items_dir: str, recs: list[dict], infos: list[dict], keys: tuple[str, ...], fn):
    buckets: dict[str, list[np.ndarray]] = {k: [] for k in keys}
    y, g = [], []
    for r, inf in zip(recs, infos):
        z = np.load(os.path.join(items_dir, f"source_{r['seed']:09d}.npz"))
        feats = fn(r, z)
        for k in keys:
            buckets[k].append(feats[k])
        y.append(np.array([inf[n]["final"] for n in r["names"]], dtype=np.float64))
        g += [r["seed"]] * len(r["names"])
    return {k: np.concatenate(v) for k, v in buckets.items()}, np.concatenate(y), np.array(g)


def _score_readout_table(
    keys: tuple[str, ...],
    X_fit: dict[str, np.ndarray],
    y_fit: np.ndarray,
    g_fit: np.ndarray,
    X_ev: dict[str, np.ndarray],
    ev_recs: list[dict],
    ev_infos: list[dict],
    strata: np.ndarray,
    boot: int,
    prefix: str = "",
):
    per: dict[str, list[dict]] = {}
    meta: dict[str, dict] = {}
    # Compute slice boundaries per eval scene
    slices = []
    off = 0
    for r in ev_recs:
        m = len(r["names"])
        slices.append((off, off + m))
        off += m

    for k in keys:
        full_name = f"{prefix}{k}" if prefix else k
        probe, pinfo = ridge_cv(X_fit[k], y_fit, g_fit)
        preds = probe.predict(X_ev[k])
        rows, cs = [], []
        for (a0, a1), r, inf in zip(slices, ev_recs, ev_infos):
            c = dict(zip(r["names"], map(float, preds[a0:a1])))
            rows.append(edges(inf, c))
            cs.append(c)
        per[full_name] = rows
        e5 = float(np.nanmean([x["_eq"] for x in rows]) / max(1e-9, float(np.nanmean([x["_gap1"] for x in rows]))))
        by_final = {
            int(fv): float(np.mean([c[n] for c, inf in zip(cs, ev_infos) for n in inf if inf[n]["final"] == fv]))
            for fv in (1, 2, 3)
        }
        meta[full_name] = {
            "dim": int(X_fit[k].shape[1]),
            "fit": pinfo,
            "E5_equal_count_spread": e5,
            "mean_c_by_final": by_final,
        }

    boot_res = bootstrap(per, strata, boot, [], seed=0)
    return meta, boot_res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit-dir", required=True)
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pixel-only", action="store_true")
    ap.add_argument("--run", default="")
    ap.add_argument("--weights", default="weights_030000.pt")
    ap.add_argument("--name", default="")
    ap.add_argument("--zero-motor", action="store_true")
    ap.add_argument("--boot", type=int, default=5000)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    t0 = time.time()
    fit_recs, fit_infos = _load_split(a.fit_dir, a.limit)
    ev_recs, ev_infos = _load_split(a.eval_dir, a.limit)
    strata = np.array([r["meta"][r["names"][0]]["shape"] for r in ev_recs])

    res: dict = {
        "fit_dir": a.fit_dir,
        "eval_dir": a.eval_dir,
        "n_fit_scenes": len(fit_recs),
        "n_eval_scenes": len(ev_recs),
        "boot": a.boot,
        "mode": "pixel_only" if a.pixel_only else "model",
    }

    if a.pixel_only:
        def _px_all(r, z):
            m = mask_hopper_moving(z["frames"], z["hopper_px_frames"], z["hopper_ring_frames"], r["ctx"])
            bm, bms = _box_pixel_stats(m, z["box_tokens_slots"], r["ctx"])
            return {
                "pixel_full_9216d": pixel_feat(m, r["ctx"]),
                "pixel_spatial_mean_36d": pixel_spatial_mean_feat(m, r["ctx"]),
                "pixel_box_mean_18d": bm,
                "pixel_box_mean_std_36d": bms,
                "motor_full": motor_feat(z["motor"], r["ctx"]),
            }

        X_fit, y_fit, g_fit = _collect_multi(a.fit_dir, fit_recs, fit_infos, PIXEL_READOUTS, _px_all)
        X_ev, _, _ = _collect_multi(a.eval_dir, ev_recs, ev_infos, PIXEL_READOUTS, _px_all)
        meta, boot_res = _score_readout_table(PIXEL_READOUTS, X_fit, y_fit, g_fit, X_ev, ev_recs, ev_infos, strata, a.boot)
        res["readouts"] = meta
        res["bootstrap"] = boot_res
    else:
        if not a.run or not a.name:
            raise SystemExit("--run and --name are required unless --pixel-only is set")
        enc, _, pred, step = load_c10_move_model(a.run, a.weights, device="cpu")
        res.update({"name": a.name, "run": a.run, "weights": a.weights, "step": step,
                    "zero_motor": bool(a.zero_motor), "motor_dim": int(getattr(pred, "motor_dim", 0))})

        def _mod_all(r, z):
            m = mask_hopper_moving(z["frames"], z["hopper_px_frames"], z["hopper_ring_frames"], r["ctx"])
            mot = None if a.zero_motor else z["motor"]
            return extract_all_model_readouts(
                m, mot, r["ctx"], r["first_post_slot"], z["box_tokens_slots"].astype(bool), enc, pred
            )

        X_fit, y_fit, g_fit = _collect_multi(a.fit_dir, fit_recs, fit_infos, MODEL_READOUTS, _mod_all)
        X_ev, _, _ = _collect_multi(a.eval_dir, ev_recs, ev_infos, MODEL_READOUTS, _mod_all)
        meta, boot_res = _score_readout_table(MODEL_READOUTS, X_fit, y_fit, g_fit, X_ev, ev_recs, ev_infos, strata, a.boot)
        res["readouts"] = meta
        res["bootstrap"] = boot_res

    res["elapsed_s"] = round(time.time() - t0, 1)
    for k in res["readouts"]:
        est = res["bootstrap"][k]
        d_dim = res["readouts"][k]["dim"]
        e5 = res["readouts"][k]["E5_equal_count_spread"]
        line = "  ".join(f"{e[:2]}={est[e]['est']:.3f}" for e in ENDPOINTS)
        ci = est["E4_size_opposed"]["ci"]
        print(f"[{k:24s}] dim={d_dim:4d}  {line} [{ci[0]:.3f},{ci[1]:.3f}]  E5={e5:.2f}", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    print(f"Saved {a.out} in {res['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
