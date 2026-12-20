"""Pure-CPU C10-Move discovery & geometry diagnostic (Workstream D, $0, zero CUDA calls).

Evaluates our already-trained 30k checkpoints (`D0`, `D1`, `D5`, `D6`, `D-Oracle`) on `N` clips
from shard-000000.tar across four diagnostic probes (GT `tokseg` is read-only evaluation only):
  1. Token geometry: `same_o`, `diff_o`, `gap`, `o_bg`, `bg_bg` on unit-norm `tgt(x)` tokens.
  2. `L+S` pseudo-label quality: default config across all 5 teachers + compact sweep on D1 & D5,
     reporting P, R, F1, ARI, det-FG-ARI, object recall (all / moving / stationary).
  3. Counterfactual causal residual on D1 & D6 predictors (`s -> s+1`):
     `cf_effect = ||pred(z_s, full) - pred(z_s, cam_only)||`, `cam_only_err`, and `full_err`.
  4. Clean-negative margin audit: where missed GT object tokens fall relative to `med` and `thr`.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
import tarfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import adjusted_rand_score, roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)

from c10_move_score import load_c10_move_model  # noqa: E402
from jepatrain.train import compute_ls_pseudo_labels  # noqa: E402
from locate_surprise import MEAN, STD  # noqa: E402

MEAN_CPU = MEAN.detach().clone().to(dtype=torch.float32).view(1, 3, 1, 1, 1)
STD_CPU = STD.detach().clone().to(dtype=torch.float32).view(1, 3, 1, 1, 1)

MODELS = [
    ("D0_Plain", "/mnt/data/jepamath/trackb/c10move-d0-plain-30k-s0", "weights_030000.pt"),
    ("D1_MotorAC", "/mnt/data/jepamath/trackb/c10move-d1-motorac-30k-s0", "weights_030000.pt"),
    ("D5_LSTeacher", "/mnt/data/jepamath/trackb/c10move-d5-lsteacher-30k-s0", "weights_030000.pt"),
    ("D6_LSMotor", "/mnt/data/jepamath/trackb/c10move-d6-ls-motor-30k-s0", "weights_030000.pt"),
    ("D_Oracle", "/mnt/data/jepamath/trackb/c10move-d-oracle-30k-s0", "weights_030000.pt"),
]


def load_clips(tar_path: str, n_clips: int) -> tuple[torch.Tensor, np.ndarray, np.ndarray]:
    """Load `n_clips` (frames [B,32,128,128,3], motor [B,8,10], tokseg [B,8,16,16]) from tar shard."""
    buckets: dict[str, dict[str, bytes]] = {}
    with tarfile.open(tar_path, "r") as tf:
        for m in tf.getmembers():
            if not m.isfile():
                continue
            key, ext = m.name.split(".", 1)
            buckets.setdefault(key, {})[ext] = tf.extractfile(m).read()
            if len(buckets) > n_clips + 2 and all(
                all(e in buckets[k] for e in ("clip.npz", "motor.npy", "tokseg.npy"))
                for k in sorted(buckets)[:n_clips]
            ):
                break
    frames_l, motor_l, seg_l = [], [], []
    for k in sorted(buckets):
        b = buckets[k]
        if not all(e in b for e in ("clip.npz", "motor.npy", "tokseg.npy")):
            continue
        fr = np.load(io.BytesIO(b["clip.npz"]))["frames"]
        mot = np.load(io.BytesIO(b["motor.npy"]))
        seg = np.load(io.BytesIO(b["tokseg.npy"]))
        frames_l.append(fr)
        motor_l.append(mot)
        seg_l.append(seg)
        if len(frames_l) >= n_clips:
            break
    x = torch.from_numpy(np.stack(frames_l)).permute(0, 4, 1, 2, 3).float() / 255.0
    x = (x - MEAN_CPU) / STD_CPU
    return x, np.stack(motor_l).astype(np.float32), np.stack(seg_l).astype(np.int64)


def classify_moving_objects(tokseg: np.ndarray, disp_thr: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Return boolean masks (is_moving_tok, is_stat_tok) matching tokseg [B,S,G,G] by centroid drift."""
    B, S, H, W = tokseg.shape
    mov = np.zeros_like(tokseg, dtype=bool)
    sta = np.zeros_like(tokseg, dtype=bool)
    yy, xx = np.mgrid[0:H, 0:W]
    for b in range(B):
        oids = [int(o) for o in np.unique(tokseg[b]) if o > 0]
        for oid in oids:
            cents = []
            for s in range(S):
                m = tokseg[b, s] == oid
                if m.any():
                    cents.append((float(yy[m].mean()), float(xx[m].mean())))
            if len(cents) < 2:
                disp = 0.0
            else:
                cs = np.array(cents)
                disp = float(np.max(np.hypot(cs[:, 0] - cs[0, 0], cs[:, 1] - cs[0, 1])))
            mask = tokseg[b] == oid
            if disp >= disp_thr:
                mov[b] |= mask
            else:
                sta[b] |= mask
    return mov, sta


def token_geometry(h_raw: torch.Tensor, tokseg_flat: np.ndarray) -> dict[str, float]:
    """Unit-norm cosine similarities: same_o, diff_o, gap, o_bg, bg_bg."""
    hn = F.normalize(h_raw.float(), dim=-1).numpy()
    B, N, _ = hn.shape
    same_o, diff_o, o_bg, bg_bg = [], [], [], []
    rng = np.random.default_rng(0)
    for b in range(B):
        lab = tokseg_flat[b]
        fg_idx = np.nonzero(lab > 0)[0]
        bg_idx = np.nonzero(lab == 0)[0]
        if len(fg_idx) < 2 or len(bg_idx) < 2:
            continue
        bg_sub = bg_idx[rng.choice(len(bg_idx), size=min(128, len(bg_idx)), replace=False)]
        sim_ff = hn[b, fg_idx] @ hn[b, fg_idx].T
        flab = lab[fg_idx]
        iu = np.triu_indices(len(fg_idx), k=1)
        same_m = flab[iu[0]] == flab[iu[1]]
        if same_m.any():
            same_o.append(float(sim_ff[iu][same_m].mean()))
        if (~same_m).any():
            diff_o.append(float(sim_ff[iu][~same_m].mean()))
        sim_fb = hn[b, fg_idx] @ hn[b, bg_sub].T
        o_bg.append(float(sim_fb.mean()))
        sim_bb = hn[b, bg_sub] @ hn[b, bg_sub].T
        biu = np.triu_indices(len(bg_sub), k=1)
        bg_bg.append(float(sim_bb[biu].mean()))
    so, do = float(np.mean(same_o)), float(np.mean(diff_o))
    return {
        "same_o": round(so, 4),
        "diff_o": round(do, 4),
        "gap": round(so - do, 4),
        "o_bg": round(float(np.mean(o_bg)), 4),
        "bg_bg": round(float(np.mean(bg_bg)), 4),
    }


def score_pseudo(pred_lab: np.ndarray, gt_lab: np.ndarray, mov_tok: np.ndarray, sta_tok: np.ndarray) -> dict[str, float]:
    B = gt_lab.shape[0]
    gt_fg = gt_lab > 0
    pr_fg = pred_lab > 0
    tp = float((gt_fg & pr_fg).sum())
    fp = float((~gt_fg & pr_fg).sum())
    fn = float((gt_fg & ~pr_fg).sum())
    prec = tp / max(1.0, tp + fp)
    rec = tp / max(1.0, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    mov_rec = float((mov_tok & pr_fg).sum()) / max(1.0, float(mov_tok.sum()))
    sta_rec = float((sta_tok & pr_fg).sum()) / max(1.0, float(sta_tok.sum()))

    aris, dfg_aris = [], []
    det_objs, tot_objs = 0, 0
    for b in range(B):
        g, p = gt_lab[b], pred_lab[b]
        if (g > 0).any() and (p > 0).any():
            aris.append(adjusted_rand_score(g, p))
            dm = (g > 0) & (p > 0)
            if dm.sum() >= 4 and len(np.unique(g[dm])) >= 2:
                dfg_aris.append(adjusted_rand_score(g[dm], p[dm]))
        for oid in np.unique(g):
            if oid == 0:
                continue
            tot_objs += 1
            if int(((g == oid) & (p > 0)).sum()) >= 2:
                det_objs += 1
    return {
        "P": round(prec, 4),
        "R": round(rec, 4),
        "F1": round(f1, 4),
        "ARI": round(float(np.mean(aris)) if aris else 0.0, 4),
        "det_FG_ARI": round(float(np.mean(dfg_aris)) if dfg_aris else 0.0, 4),
        "obj_rec": round(det_objs / max(1, tot_objs), 4),
        "mov_R": round(mov_rec, 4),
        "sta_R": round(sta_rec, 4),
        "fg_frac": round(float(pr_fg.mean()), 4),
    }


def ls_residuals(h_raw: torch.Tensor, rank: int = 8, z_mad: float = 3.5, min_fg: float = 0.02, max_fg: float = 0.08):
    """Return (err, med, thr) tensors [B, N] matching compute_ls_pseudo_labels."""
    with torch.no_grad():
        B, N, D = h_raw.shape
        hc = h_raw.float() - h_raw.float().mean(dim=1, keepdim=True)
        k = min(int(rank), D - 1, N - 1)
        q = min(D, k + 8)
        gen = torch.Generator(device="cpu").manual_seed(0)
        Q = torch.randn(B, D, q, dtype=torch.float32, generator=gen)
        eye_q = torch.eye(q, dtype=torch.float32).unsqueeze(0)
        for _ in range(2):
            Y = torch.bmm(hc, Q)
            Z = torch.bmm(hc.transpose(1, 2), Y)
            G = torch.bmm(Z.transpose(1, 2), Z)
            scale = G.diagonal(dim1=-2, dim2=-1).mean(dim=-1, keepdim=True).unsqueeze(-1).clamp(min=1e-6)
            L = torch.linalg.cholesky(G / scale + 1e-5 * eye_q)
            Q = torch.linalg.solve_triangular(L, (Z / scale.sqrt()).transpose(1, 2), upper=False).transpose(1, 2)
        B_mat = torch.bmm(hc, Q)
        C_small = torch.bmm(B_mat.transpose(1, 2), B_mat)
        _, eig_s = torch.linalg.eigh(C_small)
        Vk = torch.bmm(Q, eig_s[:, :, -k:])
        S = hc - torch.bmm(torch.bmm(hc, Vk), Vk.transpose(1, 2))
        err = S.norm(dim=-1)
        med = err.median(dim=1, keepdim=True).values
        mad = (err - med).abs().median(dim=1, keepdim=True).values.clamp(min=1e-6)
        thr_mad = med + z_mad * mad
        thr_lo = torch.quantile(err, 1.0 - max_fg, dim=1, keepdim=True)
        thr_hi = torch.quantile(err, 1.0 - min_fg, dim=1, keepdim=True)
        thr = thr_mad.clamp(min=thr_lo, max=thr_hi)
        return err.numpy(), med.numpy(), thr.numpy()


def margin_audit(h_raw: torch.Tensor, gt_lab: np.ndarray, rank: int = 8, z_mad: float = 3.5, max_fg: float = 0.08):
    err, med, thr = ls_residuals(h_raw, rank=rank, z_mad=z_mad, max_fg=max_fg)
    gt_fg = gt_lab > 0
    fg_m = err >= thr
    unc_m = (err >= med) & (err < thr)
    bg_m = err < med
    gt_fg_n = max(1.0, float(gt_fg.sum()))
    return {
        "gt_fg_in_det": round(float((gt_fg & fg_m).sum()) / gt_fg_n, 4),
        "gt_fg_in_uncertain": round(float((gt_fg & unc_m).sum()) / gt_fg_n, 4),
        "gt_fg_in_conf_bg": round(float((gt_fg & bg_m).sum()) / gt_fg_n, 4),
        "bg_purity_conf_bg": round(float((~gt_fg & bg_m).sum()) / max(1.0, float(bg_m.sum())), 4),
        "bg_purity_uncertain": round(float((~gt_fg & unc_m).sum()) / max(1.0, float(unc_m.sum())), 4),
        "bg_purity_all_non_det": round(float((~gt_fg & ~fg_m).sum()) / max(1.0, float((~fg_m).sum())), 4),
        "fg_purity_det": round(float((gt_fg & fg_m).sum()) / max(1.0, float(fg_m.sum())), 4),
    }


def score_salience(scores: np.ndarray, gt_fg: np.ndarray, mov_fg: np.ndarray, sta_fg: np.ndarray) -> dict[str, float]:
    """scores/gt_fg/mov_fg/sta_fg shape [B, n_pairs*G]."""
    y = gt_fg.ravel().astype(np.int32)
    s = scores.ravel().astype(np.float64)
    auc_all = float(roc_auc_score(y, s))
    # moving vs BG only
    mm = (mov_fg | ~gt_fg).ravel()
    auc_mov = float(roc_auc_score(mov_fg.ravel()[mm].astype(np.int32), s[mm]))
    # stationary vs BG only
    sm = (sta_fg | ~gt_fg).ravel()
    auc_sta = float(roc_auc_score(sta_fg.ravel()[sm].astype(np.int32), s[sm])) if sta_fg.any() else 0.0
    out = {"auc_all": round(auc_all, 4), "auc_mov": round(auc_mov, 4), "auc_sta": round(auc_sta, 4)}
    for frac in (0.06, 0.10):
        thr = np.quantile(scores, 1.0 - frac, axis=1, keepdims=True)
        pr = scores >= thr
        tp = float((gt_fg & pr).sum())
        p = tp / max(1.0, float(pr.sum()))
        r = tp / max(1.0, float(gt_fg.sum()))
        f1 = 2 * p * r / max(1e-9, p + r)
        mr = float((mov_fg & pr).sum()) / max(1.0, float(mov_fg.sum()))
        sr = float((sta_fg & pr).sum()) / max(1.0, float(sta_fg.sum()))
        tag = f"top{int(frac * 100)}"
        out[tag] = {"P": round(p, 4), "R": round(r, 4), "F1": round(f1, 4), "mov_R": round(mr, 4), "sta_R": round(sr, 4)}
    return out


@torch.no_grad()
def counterfactual_probe(enc, tgt, pred, x: torch.Tensor, motor_np: np.ndarray, tokseg_flat: np.ndarray,
                         mov_flat: np.ndarray, sta_flat: np.ndarray, batch: int = 8) -> dict[str, dict]:
    B, _, T, _, _ = x.shape
    S = enc.slots
    G = enc.tokens_per_slot
    n_pairs = S - 1
    cf_list, cam_list, full_list = [], [], []
    base_tok = torch.arange(G)
    for i0 in range(0, B, batch):
        xb = x[i0 : i0 + batch]
        mb = xb.shape[0]
        mot_full = torch.from_numpy(motor_np[i0 : i0 + batch])  # [mb, S, 10]
        mot_cam = mot_full.clone()
        mot_cam[:, :, :7] = 0.0  # zero claw pos/delta/grip, keep camera delta [7:10]
        h_raw = tgt(xb).float()
        h = F.layer_norm(h_raw, (h_raw.size(-1),))
        cf_b, cam_b, full_b = [], [], []
        for s in range(n_pairs):
            t0, t1 = s * enc.tubelet, (s + 1) * enc.tubelet
            ctx_idx = (s * G + base_tok).unsqueeze(0).expand(mb, -1)
            tgt_idx = ((s + 1) * G + base_tok).unsqueeze(0).expand(mb, -1)
            z_s = enc(xb[:, :, :t1], keep=base_tok.unsqueeze(0).expand(mb, -1))
            # Shift pos indexing via pred(z_s, ctx_idx, tgt_idx) directly
            # wait: enc sees frames [0:t1], so tokens of slot s are at s*G .. (s+1)*G
            z_full = enc(xb[:, :, :t1], keep=ctx_idx)
            p_full = pred(z_full, ctx_idx, tgt_idx, motor=mot_full).float()
            p_cam = pred(z_full, ctx_idx, tgt_idx, motor=mot_cam).float()
            h_next = h[:, (s + 1) * G : (s + 2) * G]
            cf_b.append((p_full - p_cam).norm(dim=-1).numpy())
            cam_b.append((p_cam - h_next).norm(dim=-1).numpy())
            full_b.append((p_full - h_next).norm(dim=-1).numpy())
        cf_list.append(np.concatenate(cf_b, axis=1))
        cam_list.append(np.concatenate(cam_b, axis=1))
        full_list.append(np.concatenate(full_b, axis=1))
    gt_next = tokseg_flat[:, G:] > 0
    mov_next = mov_flat[:, G:]
    sta_next = sta_flat[:, G:]
    return {
        "cf_effect": score_salience(np.concatenate(cf_list, axis=0), gt_next, mov_next, sta_next),
        "cam_only_err": score_salience(np.concatenate(cam_list, axis=0), gt_next, mov_next, sta_next),
        "full_err_old_d2": score_salience(np.concatenate(full_list, axis=0), gt_next, mov_next, sta_next),
    }


@torch.no_grad()
def encode_tgt_batched(tgt, x: torch.Tensor, batch: int = 8) -> torch.Tensor:
    outs = []
    for i0 in range(0, x.shape[0], batch):
        outs.append(tgt(x[i0 : i0 + batch]).float())
    return torch.cat(outs, dim=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tar", default="/mnt/data/jepamath/c10_move_train_128/train/possible/shard-000000.tar")
    ap.add_argument("--n-clips", type=int, default=24)
    ap.add_argument("--out", default="/mnt/data/jepamath/trackb/readout_diag/discovery_diag.json")
    a = ap.parse_args()

    t0 = time.time()
    print(f"Loading {a.n_clips} clips from {a.tar} (CPU-only)...", flush=True)
    x, motor_np, tokseg = load_clips(a.tar, a.n_clips)
    B, S, H, W = tokseg.shape
    tokseg_flat = tokseg.reshape(B, S * H * W)
    mov_tok, sta_tok = classify_moving_objects(tokseg, disp_thr=0.5)
    mov_flat, sta_flat = mov_tok.reshape(B, -1), sta_tok.reshape(B, -1)
    print(f"Loaded {B} clips; gt_fg_frac={(tokseg_flat > 0).mean():.4f} (mov={mov_flat.mean():.4f}, sta={sta_flat.mean():.4f})", flush=True)

    results = {"n_clips": B, "gt_fg_frac": float((tokseg_flat > 0).mean()), "mov_frac": float(mov_flat.mean()), "sta_frac": float(sta_flat.mean()), "probe1_geom": {}, "probe2_ls_default": {}, "probe2_ls_sweep": {}, "probe3_counterfactual": {}, "probe4_margin": {}}

    cached_h = {}
    for name, run_dir, wt in MODELS:
        tm = time.time()
        enc, tgt, pred, step = load_c10_move_model(run_dir, wt, device="cpu")
        h_raw = encode_tgt_batched(tgt, x, batch=6)
        cached_h[name] = h_raw
        g = token_geometry(h_raw, tokseg_flat)
        results["probe1_geom"][name] = g
        lab, fg_f, ncls = compute_ls_pseudo_labels(h_raw, rank=8, z_mad=3.5, min_fg=0.02, max_fg=0.08, cos_thr=0.25, grid=H, r0=2.2, v_t=0.5)
        sc = score_pseudo(lab.numpy(), tokseg_flat, mov_flat, sta_flat)
        sc["ncls"] = round(float(ncls), 2)
        results["probe2_ls_default"][name] = sc
        print(f"[{name:12s}] step={step} ({time.time()-tm:.1f}s) geom={g} | L+S(def): P={sc['P']:.3f} R={sc['R']:.3f} F1={sc['F1']:.3f} ARI={sc['ARI']:.3f} detFG={sc['det_FG_ARI']:.3f} objR={sc['obj_rec']:.3f} movR={sc['mov_R']:.3f} staR={sc['sta_R']:.3f}", flush=True)

        if name in ("D0_Plain", "D1_MotorAC", "D5_LSTeacher"):
            ma = margin_audit(h_raw, tokseg_flat, rank=8, z_mad=3.5, max_fg=0.08)
            results["probe4_margin"][name] = ma
            print(f"   margin(def): {ma}", flush=True)

        if name in ("D1_MotorAC", "D6_LSMotor"):
            tc = time.time()
            cf = counterfactual_probe(enc, tgt, pred, x, motor_np, tokseg_flat, mov_flat, sta_flat, batch=6)
            results["probe3_counterfactual"][name] = cf
            print(f"   counterfactual ({time.time()-tc:.1f}s):", flush=True)
            for k, v in cf.items():
                print(f"     {k:16s}: auc_all={v['auc_all']:.3f} auc_mov={v['auc_mov']:.3f} auc_sta={v['auc_sta']:.3f} | top6={v['top6']} | top10={v['top10']}", flush=True)

    print("\n--- Probe 2 Sweep (D1_MotorAC & D5_LSTeacher) ---", flush=True)
    for name in ("D1_MotorAC", "D5_LSTeacher"):
        h_raw = cached_h[name]
        best = None
        rows = []
        for rank in (4, 8, 12):
            for max_fg in (0.08, 0.14, 0.20):
                for cos_thr in (0.25, 0.35, 0.45):
                    lab, _, ncls = compute_ls_pseudo_labels(h_raw, rank=rank, z_mad=3.5, min_fg=0.02, max_fg=max_fg, cos_thr=cos_thr, grid=H, r0=2.2, v_t=0.5)
                    sc = score_pseudo(lab.numpy(), tokseg_flat, mov_flat, sta_flat)
                    sc.update({"rank": rank, "max_fg": max_fg, "cos_thr": cos_thr, "ncls": round(float(ncls), 2)})
                    rows.append(sc)
                    key = (sc["F1"], sc["det_FG_ARI"])
                    if best is None or key > (best["F1"], best["det_FG_ARI"]):
                        best = sc
        # top 5 by F1 and top 3 by det_FG_ARI
        top_f1 = sorted(rows, key=lambda r: r["F1"], reverse=True)[:5]
        top_ari = sorted(rows, key=lambda r: r["det_FG_ARI"], reverse=True)[:3]
        results["probe2_ls_sweep"][name] = {"all": rows, "top_f1": top_f1, "top_det_fg_ari": top_ari}
        print(f"  {name} top F1:", flush=True)
        for r in top_f1:
            print(f"    r={r['rank']:2d} mfg={r['max_fg']:.2f} cos={r['cos_thr']:.2f}: P={r['P']:.3f} R={r['R']:.3f} F1={r['F1']:.3f} ARI={r['ARI']:.3f} detFG={r['det_FG_ARI']:.3f} objR={r['obj_rec']:.3f} movR={r['mov_R']:.3f} staR={r['sta_R']:.3f}", flush=True)
        print(f"  {name} top det_FG_ARI:", flush=True)
        for r in top_ari:
            print(f"    r={r['rank']:2d} mfg={r['max_fg']:.2f} cos={r['cos_thr']:.2f}: P={r['P']:.3f} R={r['R']:.3f} F1={r['F1']:.3f} ARI={r['ARI']:.3f} detFG={r['det_FG_ARI']:.3f} objR={r['obj_rec']:.3f} movR={r['mov_R']:.3f} staR={r['sta_R']:.3f}", flush=True)

    # Also test D1_MotorAC margin at max_fg=0.14
    ma14 = margin_audit(cached_h["D1_MotorAC"], tokseg_flat, rank=8, z_mad=3.5, max_fg=0.14)
    results["probe4_margin"]["D1_MotorAC_mfg014"] = ma14
    print(f"\n  D1 margin (max_fg=0.14): {ma14}", flush=True)

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(results, f, indent=1)
    print(f"\nSaved {a.out} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
