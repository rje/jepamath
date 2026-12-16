"""Stage 2 evaluation suite & shortcut audit (E-List, E-Count, E-GiveN, Wynn Knower Level).

Scores a Stage-1 or Stage-2 JEPA checkpoint on `stage2_eval_128` using the exact training-time
normalized L1 latent prediction energy in slots 6..7 (`keep = SLOTS_67` on target encoder -> zero
context leak from slots 0..5).

Usage:
    # Shortcut audit only (<2s, no model loaded)
    CUDA_VISIBLE_DEVICES= PYTHONPATH=src python scripts/eval_stage2.py \
        --audit-only --eval-dir /mnt/data/jepamath/stage2_eval_128 \
        --out /mnt/data/jepamath/trackb/stage2_shortcut_audit.json

    # Neural checkpoint evaluation
    CUDA_VISIBLE_DEVICES= PYTHONPATH=src python scripts/eval_stage2.py \
        --run /mnt/data/jepamath/trackb/cloud-stage0-linear-100k-s0 \
        --weights weights_100000.pt --name stage0-s0-pre-stage2 \
        --eval-dir /mnt/data/jepamath/stage2_eval_128 \
        --out /mnt/data/jepamath/trackb/stage2_pre_baseline.json --device cpu
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
from scipy.stats import spearmanr
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from jepaeval.vjepa import IMAGENET_MEAN, IMAGENET_STD  # noqa: E402
from jepatrain.model import Encoder, Predictor  # noqa: E402
from jepatrain.reeval import load_run  # noqa: E402

TIE_ATOL = 1e-6
KNOWER_NAMES = {
    0: "non-knower", 1: "1-knower", 2: "2-knower", 3: "3-knower",
    4: "4-knower", 5: "5-knower", 6: "CP-knower",
}


def _load_model(run: str, weights: str, device: str):
    if weights != "untrained":
        enc, tgt, pred, step = load_run(run, weights, device=device)
    else:
        with open(os.path.join(run, "args.json")) as f:
            args = json.load(f)
        torch.manual_seed(0)
        mk = lambda: Encoder(
            img=args["res"], patch=args["patch"], dim=args["dim"], depth=args["depth"], heads=args["dim"] // 64
        ).to(device)
        enc, tgt = mk(), mk()
        tgt.load_state_dict(enc.state_dict())
        pred = Predictor(enc, dim=args["pred_dim"], depth=args["pred_depth"], heads=args["pred_dim"] // 32).to(device)
        step = 0
    enc.eval(); tgt.eval(); pred.eval()
    return enc, tgt, pred, int(step)


def _prep(fr: np.ndarray, mean: torch.Tensor, std: torch.Tensor, device: str) -> torch.Tensor:
    """Convert uint8 [..., T, H, W, 3] numpy array -> float32 normalized tensor [..., 3, T, H, W]."""
    arr = fr[None] if fr.ndim == 4 else fr
    x = torch.from_numpy(arr).permute(0, 4, 1, 2, 3).to(device=device, dtype=torch.float32) / 255.0
    return (x - mean) / std


@torch.no_grad()
def _score_candidates(
    ctx_frames_list: list[tuple[str, np.ndarray, int]],
    cands: np.ndarray,
    spatial_mask: np.ndarray,
    enc: Encoder,
    tgt: Encoder,
    pred: Predictor,
    mean: torch.Tensor,
    std: torch.Tensor,
    device: str,
    act: int | torch.Tensor | None = None,
) -> dict[str, dict[str, np.ndarray]]:
    """Compute [8] L2 latent prediction energies (per-token 'tok' & per-slot pooled 'pool') over slots 6..7."""
    G = enc.grid * enc.grid
    N_TOK = enc.slots * G
    slots_67 = torch.arange(6 * G, 8 * G, device=device)

    flat_m = np.flatnonzero(spatial_mask.reshape(-1))
    M_sp = len(flat_m)
    m_t = torch.from_numpy(flat_m).to(device=device, dtype=torch.long)
    rel_idx = torch.cat([m_t, m_t + G])

    # Build target candidate slots 6..7 ONCE (keep=slots_67 discards slots 0..5 before Transformer blocks -> zero leak)
    b = torch.zeros((cands.shape[0], 3, enc.frames, cands.shape[2], cands.shape[3]),
                    device=device, dtype=torch.float32)
    b[:, :, 24:32] = _prep(cands, mean, std, device)
    h = tgt(b, keep=slots_67.unsqueeze(0).expand(cands.shape[0], -1)).float()
    T = F.layer_norm(h, (h.size(-1),))[:, rel_idx]  # [8, 2*M_sp, D]
    T_raw = T.view(cands.shape[0], 2, M_sp, -1)
    T_pool = T_raw.mean(dim=2)  # [8, 2, D]

    act_t = None
    if act is not None:
        act_t = torch.tensor([int(act)], device=device, dtype=torch.long) if isinstance(act, int) else act

    out: dict[str, dict[str, np.ndarray]] = {}
    for label, ctx_fr, n_ctx_slots in ctx_frames_list:
        n_ctx = n_ctx_slots * G
        z = enc(_prep(ctx_fr, mean, std, device))
        ctx_idx = torch.arange(n_ctx, device=device).unsqueeze(0)
        tgt_idx = torch.arange(n_ctx, N_TOK, device=device).unsqueeze(0)
        P_all = pred(z, ctx_idx, tgt_idx, act=act_t).float()
        off = 6 * G - n_ctx
        P = P_all[0, off + rel_idx]  # [2*M_sp, D]
        P_raw = P.view(2, M_sp, -1)
        P_pool = P_raw.mean(dim=1)  # [2, D]
        out[label] = {
            "tok": (P_raw.unsqueeze(0) - T_raw).pow(2).mean(dim=(1, 2, 3)).cpu().numpy(),
            "pool": (P_pool.unsqueeze(0) - T_pool).pow(2).mean(dim=(1, 2)).cpu().numpy(),
        }
    return out


@torch.no_grad()
def _score_given_bayes(
    box_cands: np.ndarray,
    sign_cands: np.ndarray,
    sign_mask: np.ndarray,
    enc: Encoder,
    tgt: Encoder,
    pred: Predictor,
    mean: torch.Tensor,
    std: torch.Tensor,
    device: str,
) -> np.ndarray:
    """Compute [8, 8] L2 energy matrix E[k, s] for cand_k (slot 0) predicting sign S_{s+1} (slots 6..7)."""
    G = enc.grid * enc.grid
    N_TOK = enc.slots * G
    slots_67 = torch.arange(6 * G, 8 * G, device=device)

    flat_m = np.flatnonzero(sign_mask.reshape(-1))
    m_t = torch.from_numpy(flat_m).to(device=device, dtype=torch.long)
    rel_idx = torch.cat([m_t, m_t + G])

    b = torch.zeros((sign_cands.shape[0], 3, enc.frames, sign_cands.shape[2], sign_cands.shape[3]),
                    device=device, dtype=torch.float32)
    b[:, :, 24:32] = _prep(sign_cands, mean, std, device)
    h = tgt(b, keep=slots_67.unsqueeze(0).expand(sign_cands.shape[0], -1)).float()
    T = F.layer_norm(h, (h.size(-1),))[:, rel_idx]

    z = enc(_prep(box_cands[:, :4], mean, std, device))
    n_c = box_cands.shape[0]
    ctx_idx = torch.arange(G, device=device).unsqueeze(0).expand(n_c, -1)
    tgt_idx = torch.arange(G, N_TOK, device=device).unsqueeze(0).expand(n_c, -1)
    off = 6 * G - G
    P = pred(z, ctx_idx, tgt_idx).float()[:, off + rel_idx]
    return (P.unsqueeze(1) - T.unsqueeze(0)).pow(2).mean(dim=(2, 3)).cpu().numpy().astype(np.float64)


def bayes_given_energies(energy_matrix: np.ndarray, true_n: int) -> tuple[np.ndarray, np.ndarray]:
    """Convert [8, 8] cand_k -> S_s matrix into (bayes_centered, bayes_margin) score vectors."""
    e = np.asarray(energy_matrix, dtype=np.float64)
    col = e[:, true_n - 1]
    e_centered = col - e.mean(axis=1)
    e_margin = col - np.min(np.delete(e, true_n - 1, axis=1), axis=1)
    return e_centered, e_margin


def _record_egiven_row(es: np.ndarray, true_n: int, size_mode: str, opp_idxs: range) -> dict:
    sc = _tie_scores(es, true_n, min_val=1)
    sc["size_mode"] = size_mode
    e_true = float(es[true_n - 1])
    sc["pairwise_opposed"] = float(np.mean([
        0.5 if abs(e_true - float(es[k])) <= TIE_ATOL else float(e_true < float(es[k]))
        for k in opp_idxs
    ]))
    return sc


def _stratified_subset(rows: list[dict], limit: int, key_fn) -> list[dict]:
    if limit <= 0 or limit >= len(rows):
        return rows
    buckets: dict[object, list[dict]] = {}
    for r in rows:
        buckets.setdefault(key_fn(r), []).append(r)
    chosen: list[dict] = []
    keys = sorted(buckets.keys(), key=lambda x: str(x))
    i = 0
    while len(chosen) < limit:
        progressed = False
        for k in keys:
            if i < len(buckets[k]):
                chosen.append(buckets[k][i])
                progressed = True
                if len(chosen) >= limit:
                    break
        if not progressed:
            break
        i += 1
    return chosen


def _tie_scores(energies: np.ndarray, true_val: int, min_val: int = 1) -> dict:
    """Return exact credit, pm1 credit, hard argmin pred (1-based or min_val-based), and abs error."""
    e = np.asarray(energies, dtype=np.float64)
    tied = np.flatnonzero(e <= e.min() + TIE_ATOL)
    idx_true = true_val - min_val
    exact = float(idx_true in tied) / len(tied)
    pm1 = float(np.mean([abs(int(k) - idx_true) <= 1 for k in tied]))
    mae = float(np.mean([abs(int(k) - idx_true) for k in tied]))
    pred_k = int(e.argmin()) + min_val
    return {"exact": exact, "pm1": pm1, "mae": mae, "pred": pred_k, "tied": tied + min_val, "true": true_val}


def _safe_spearman(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 3 or np.std(y_true) < 1e-12 or np.std(y_pred) < 1e-12:
        return 0.0
    rho = float(spearmanr(y_true, y_pred).statistic)
    return 0.0 if np.isnan(rho) else rho


def _stratified_boot_ci(rows: list[dict], strata_vals: list, fn, n_boot: int, seed: int = 0) -> list[float]:
    if not rows or n_boot <= 0:
        v = float(fn(rows)) if rows else 0.0
        return [v, v]
    rng = np.random.default_rng(seed)
    groups: dict[object, np.ndarray] = {}
    for idx, s in enumerate(strata_vals):
        groups.setdefault(s, []).append(idx)
    g_arrs = [np.asarray(v, dtype=int) for v in groups.values()]
    vals = []
    for _ in range(n_boot):
        pick = np.concatenate([rng.choice(g, len(g), replace=True) for g in g_arrs])
        vals.append(float(fn([rows[i] for i in pick])))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return [float(lo), float(hi)]


def _summarize_group(rows: list[dict], boot: int, seed: int = 0) -> dict:
    if not rows:
        return {"n": 0, "exact": 0.0, "pm1": 0.0, "mae": 0.0, "rho": 0.0}
    exact = float(np.mean([r["exact"] for r in rows]))
    pm1 = float(np.mean([r["pm1"] for r in rows]))
    mae = float(np.mean([r["mae"] for r in rows]))
    yt = np.array([r["true"] for r in rows], dtype=float)
    yp = np.array([r["pred"] for r in rows], dtype=float)
    rho = _safe_spearman(yt, yp)
    out: dict = {"n": len(rows), "exact": exact, "pm1": pm1, "mae": mae, "rho": rho}
    if boot > 0:
        strata = [(r["true"], r.get("size_mode", "all")) for r in rows]
        out["exact_ci"] = _stratified_boot_ci(rows, strata, lambda xs: np.mean([x["exact"] for x in xs]), boot, seed)
        out["pm1_ci"] = _stratified_boot_ci(rows, strata, lambda xs: np.mean([x["pm1"] for x in xs]), boot, seed + 1)
    return out


def _wynn_knower(rows: list[dict]) -> dict:
    """Compute per-k hit/false-alarm rates and highest consecutive Wynn Knower Level (1..6 + 7..8 check)."""
    per_k: dict[str, dict] = {}
    for k in range(1, 9):
        pos = [r for r in rows if r["true"] == k]
        neg = [r for r in rows if r["true"] != k]
        hit = float(np.mean([1.0 / len(r["tied"]) if k in r["tied"] else 0.0 for r in pos])) if pos else 0.0
        fa = float(np.mean([1.0 / len(r["tied"]) if k in r["tied"] else 0.0 for r in neg])) if neg else 0.0
        passed = (len(pos) > 0) and (hit >= 2.0 / 3.0) and (fa < 1.0 / 3.0)
        per_k[str(k)] = {"n_pos": len(pos), "hit": hit, "fa": fa, "pass": bool(passed)}

    lvl = 0
    for k in range(1, 7):
        if per_k[str(k)]["pass"]:
            lvl = k
        else:
            break
    extrap_78 = per_k["7"]["pass"] and per_k["8"]["pass"]
    return {
        "level_num": lvl,
        "level_label": KNOWER_NAMES[lvl],
        "extrap_7_pass": per_k["7"]["pass"],
        "extrap_8_pass": per_k["8"]["pass"],
        "extrap_78_pass": bool(extrap_78),
        "per_k": per_k,
    }


def _summarize_ecount(rows: list[dict], boot: int) -> dict:
    out: dict = {"overall": _summarize_group(rows, boot, seed=10)}
    subsets = {
        "N_1_6": lambda r: r["true"] <= 6,
        "N_7_8": lambda r: r["true"] >= 7,
        "area_matched": lambda r: r["size_mode"] == "area_matched",
        "size_opposed": lambda r: r["size_mode"] == "size_opposed",
        "N_1_6_area_matched": lambda r: r["true"] <= 6 and r["size_mode"] == "area_matched",
        "N_1_6_size_opposed": lambda r: r["true"] <= 6 and r["size_mode"] == "size_opposed",
        "N_7_8_area_matched": lambda r: r["true"] >= 7 and r["size_mode"] == "area_matched",
        "N_7_8_size_opposed": lambda r: r["true"] >= 7 and r["size_mode"] == "size_opposed",
    }
    for name, pred_fn in subsets.items():
        sub = [r for r in rows if pred_fn(r)]
        out[name] = _summarize_group(sub, boot if name in ("N_1_6", "N_7_8", "area_matched", "size_opposed") else 0, seed=20)
    return out


def _summarize_egiven(rows: list[dict], boot: int) -> dict:
    out = _summarize_ecount(rows, boot)
    so_rows = [r for r in rows if r["size_mode"] == "size_opposed"]
    if so_rows:
        pw_vals = [r["pairwise_opposed"] for r in so_rows]
        out["pairwise_size_opposed"] = float(np.mean(pw_vals))
        if boot > 0:
            strata = [(r["true"], r["size_mode"]) for r in so_rows]
            out["pairwise_size_opposed_ci"] = _stratified_boot_ci(
                so_rows, strata, lambda xs: np.mean([x["pairwise_opposed"] for x in xs]), boot, seed=30,
            )
    wk = _wynn_knower(rows)
    if boot > 0 and rows:
        strata = [(r["true"], r["size_mode"]) for r in rows]
        wk["level_num_ci"] = _stratified_boot_ci(rows, strata, lambda xs: _wynn_knower(xs)["level_num"], boot, seed=40)
    out["wynn_knower"] = wk
    return out


def run_shortcut_audit(ecount_meta: list[dict], egiven_meta: list[dict]) -> dict:
    """Compute naive pixel-area & pointing-duration shortcut ceilings on the eval benchmark."""
    so_count = [r for r in ecount_meta if r["size_mode"] == "size_opposed"]
    # Positive monotonic rank/octile predictor on area -> N (smallest area predicted as N=1 .. largest as N=8)
    ecount_area_acc = 0.0
    if so_count:
        areas = np.array([r["box_obj_area_px"] for r in so_count], dtype=float)
        ns = np.array([r["N"] for r in so_count], dtype=int)
        order = np.argsort(areas, kind="mergesort")
        pred_n = np.empty_like(ns)
        for rank_idx, item_idx in enumerate(order):
            pred_n[item_idx] = min(8, (rank_idx * 8) // len(order) + 1)
        ecount_area_acc = float(np.mean(pred_n == ns))

    durs = np.array([r["point_duration_s"] for r in ecount_meta], dtype=float)
    n_all = np.array([r["N"] for r in ecount_meta], dtype=float)
    dur_corr = 0.0 if (len(durs) < 2 or durs.std() < 1e-12) else abs(float(np.corrcoef(durs, n_all)[0, 1]))

    so_given = [r for r in egiven_meta if r["size_mode"] == "size_opposed"]
    egiven_area_hits = []
    strict_inv = []
    for r in so_given:
        ca = np.asarray(r["cand_areas_px"], dtype=float)
        strict_inv.append(float(ca[4:].max() < ca[:4].min()))
        # Naive area-rank matcher: predicts k whose candidate area rank matches N (1..8 sorted increasing)
        ranked_k = int(np.argsort(ca, kind="mergesort")[r["N"] - 1]) + 1
        egiven_area_hits.append(float(ranked_k == r["N"]))

    return {
        "n_ecount": len(ecount_meta),
        "n_ecount_size_opposed": len(so_count),
        "n_egiven_size_opposed": len(so_given),
        "ecount_area_size_opposed_acc": ecount_area_acc,
        "egiven_area_size_opposed_acc": float(np.mean(egiven_area_hits)) if egiven_area_hits else 0.0,
        "ecount_duration_corr_N": dur_corr,
        "egiven_size_opposed_strict_inversion_rate": float(np.mean(strict_inv)) if strict_inv else 0.0,
        "passed": bool(
            ecount_area_acc < 0.10
            and (float(np.mean(egiven_area_hits)) if egiven_area_hits else 0.0) < 0.10
            and dur_corr < 0.15
            and (float(np.mean(strict_inv)) if strict_inv else 1.0) >= 0.95
        ),
    }


def evaluate_stage2(args) -> dict:
    with open(os.path.join(args.eval_dir, "manifest.json")) as f:
        man = json.load(f)

    elist_items = _stratified_subset(man["elist"], args.limit, lambda r: r["target_end"])
    ecount_items = _stratified_subset(man["ecount"], args.limit, lambda r: (r["N"], r["size_mode"]))
    egiven_items = _stratified_subset(man["egiven"], args.limit, lambda r: (r["N"], r["size_mode"]))

    audit = run_shortcut_audit(ecount_items, egiven_items)
    result: dict = {
        "name": args.name or (os.path.basename(args.run.rstrip("/")) if args.run else "audit-only"),
        "eval_dir": args.eval_dir,
        "limit": args.limit,
        "shortcut_audit": audit,
    }
    if args.audit_only:
        return result

    if not args.run:
        raise ValueError("--run is required unless --audit-only is set")

    t0 = time.monotonic()
    enc, tgt, pred, step = _load_model(args.run, args.weights, args.device)
    mean = torch.tensor(IMAGENET_MEAN, device=args.device, dtype=torch.float32).view(1, 3, 1, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=args.device, dtype=torch.float32).view(1, 3, 1, 1, 1)
    result.update({"run": args.run, "weights": args.weights, "step": step, "device": args.device})

    # 1. E-List (predict S_{target_end} in slots 6..7 from context slots 0..5)
    elist_rows = []
    for row in elist_items:
        d = np.load(os.path.join(args.eval_dir, row["file"]))
        es = _score_candidates(
            [("slots0_5", d["frames"][:24], 6)], d["sign_candidates"], d["sign_tokens"],
            enc, tgt, pred, mean, std, args.device,
        )["slots0_5"]["tok"]
        sc = _tie_scores(es, row["target_end"], min_val=1)
        elist_rows.append(sc)
    result["E_List"] = {
        "overall": _summarize_group(elist_rows, args.boot, seed=100),
        "S_2_6": _summarize_group([r for r in elist_rows if r["true"] <= 6], args.boot, seed=101),
        "S_7_8": _summarize_group([r for r in elist_rows if r["true"] >= 7], args.boot, seed=102),
    }

    # 2. E-Count (routine slots 0..5, nohint slots 0..5, static slot 0; deterministic finger spots -> 'tok')
    ecount_rows: dict[str, list[dict]] = {"routine": [], "nohint": [], "static": []}
    for row in ecount_items:
        d = np.load(os.path.join(args.eval_dir, row["file"]))
        scores = _score_candidates(
            [("routine", d["frames"][:24], 6), ("nohint", d["frames_nohint"][:24], 6), ("static", d["frames"][:4], 1)],
            d["sign_candidates"], d["sign_tokens"], enc, tgt, pred, mean, std, args.device,
        )
        for mode, d_es in scores.items():
            sc = _tie_scores(d_es["tok"], row["N"], min_val=1)
            sc["size_mode"] = row["size_mode"]
            ecount_rows[mode].append(sc)
    result["E_Count"] = {mode: _summarize_ecount(rows, args.boot) for mode, rows in ecount_rows.items()}

    # 3. E-GiveN (pure_request slot 0 only, transfer_check slots 0..5, plus Bayes-inverted cand_k -> S_N)
    egiven_rows: dict[str, list[dict]] = {
        "pure_request": [], "pure_request_tok": [],
        "transfer_check": [], "transfer_check_tok": [],
        "bayes_centered": [], "bayes_margin": [],
    }
    mode_map = [
        ("pure_request", "pure_request", "pool"),
        ("pure_request_tok", "pure_request", "tok"),
        ("transfer_check", "transfer_check", "pool"),
        ("transfer_check_tok", "transfer_check", "tok"),
    ]
    for row in egiven_items:
        d = np.load(os.path.join(args.eval_dir, row["file"]))
        scores = _score_candidates(
            [("pure_request", d["frames"][:4], 1), ("transfer_check", d["frames"][:24], 6)],
            d["box_candidates"], d["box_tokens"], enc, tgt, pred, mean, std, args.device,
        )
        true_n = row["N"]
        opp_idxs = range(4, 8) if true_n <= 4 else range(0, 4)
        for out_key, base_key, metric_key in mode_map:
            egiven_rows[out_key].append(_record_egiven_row(scores[base_key][metric_key], true_n, row["size_mode"], opp_idxs))
        if "sign_candidates" in d:
            E_mat = _score_given_bayes(
                d["box_candidates"], d["sign_candidates"], d["sign_tokens"],
                enc, tgt, pred, mean, std, args.device,
            )
            e_cent, e_marg = bayes_given_energies(E_mat, true_n)
            egiven_rows["bayes_centered"].append(_record_egiven_row(e_cent, true_n, row["size_mode"], opp_idxs))
            egiven_rows["bayes_margin"].append(_record_egiven_row(e_marg, true_n, row["size_mode"], opp_idxs))
    result["E_GiveN"] = {
        mode: _summarize_egiven(rows, args.boot)
        for mode, rows in egiven_rows.items() if rows
    }
    result["elapsed_s"] = round(time.monotonic() - t0, 2)
    return result


def main():
    ap = argparse.ArgumentParser(prog="eval_stage2")
    ap.add_argument("--run", default="")
    ap.add_argument("--weights", default="weights_100000.pt")
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="")
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--audit-only", action="store_true")
    a = ap.parse_args()

    res = evaluate_stage2(a)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)

    sa = res["shortcut_audit"]
    print(f"[stage2-audit] ecount_area_so={sa['ecount_area_size_opposed_acc']:.3f} "
          f"egiven_area_so={sa['egiven_area_size_opposed_acc']:.3f} "
          f"dur_corr={sa['ecount_duration_corr_N']:.3f} "
          f"inv_rate={sa['egiven_size_opposed_strict_inversion_rate']:.3f} passed={sa['passed']}")
    if not a.audit_only:
        el = res["E_List"]
        ec = res["E_Count"]
        eg = res["E_GiveN"]
        pr = eg["pure_request"]
        prt = eg["pure_request_tok"]
        tc = eg["transfer_check"]
        tct = eg["transfer_check_tok"]
        bayes_str = ""
        if "bayes_centered" in eg:
            bc = eg["bayes_centered"]
            bayes_str = (
                f" | bayes={bc['overall']['exact']:.3f} ({bc['wynn_knower']['level_label']}, "
                f"1-6:{bc['N_1_6']['exact']:.3f}, pw_so={bc.get('pairwise_size_opposed', 0.0):.3f})"
            )
        print(f"[stage2-eval {res['name']} step={res['step']}] "
              f"E-List={el['overall']['exact']:.3f} (2-6:{el['S_2_6']['exact']:.3f}, 7-8:{el['S_7_8']['exact']:.3f}) | "
              f"E-Count routine={ec['routine']['overall']['exact']:.3f} nohint={ec['nohint']['overall']['exact']:.3f} "
              f"static={ec['static']['overall']['exact']:.3f} | "
              f"E-GiveN pure_pool={pr['overall']['exact']:.3f} ({pr['wynn_knower']['level_label']}, "
              f"pw_so={pr.get('pairwise_size_opposed', 0.0):.3f}) pure_tok={prt['overall']['exact']:.3f} | "
              f"xfer_pool={tc['overall']['exact']:.3f} ({tc['wynn_knower']['level_label']}) "
              f"xfer_tok={tct['overall']['exact']:.3f}{bayes_str} in {res['elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()
