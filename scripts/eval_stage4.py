"""Stage 4 evaluation suite & shortcut/operator-ink audit (Grounded Symbolic Arithmetic).

Reads packed `stage4_eval_128.tar` (or loose `items/*.npz`) and scores Stage-3/Stage-4 JEPA
checkpoints across:
  1. E_SymArith (Font B & Font A: oneshot_direct/chain, counton_trace_direct/chain, self_rollout)
  2. E_PhysArith (Font B: routine & nohint; phys2sign & zero-shot phys2sym_chain)
  3. E_Sym2Phys (Font B: same-scene octuple Bayes-inverted equation -> tray candidates)
  4. E_Retention (list_fwd, list_bwd, Sign->Glyph Font B, Glyph->Sign Font B)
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

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from eval_stage2 import (  # noqa: E402
    TIE_ATOL, _load_model, _prep, _record_egiven_row, _safe_spearman, _score_candidates,
    _stratified_boot_ci, _stratified_subset, _summarize_ecount, _summarize_egiven,
    _summarize_group, _tie_scores, bayes_given_energies, run_shortcut_audit,
)
from eval_stage3 import _EvalReader, _expand_cands, _predict_slots67  # noqa: E402
from jepaeval.vjepa import IMAGENET_MEAN, IMAGENET_STD  # noqa: E402
from jepagen.glyph_fonts import FONT_A_FILES, FONT_B_FILES  # noqa: E402

UNSEEN_ADD_78_CORE = {(2, 5), (3, 4), (4, 3), (5, 2), (3, 5), (4, 4), (5, 3)}
DEFAULT_OCT_OPS = ["-", "-", "-", "-", "+", "+", "+", "+"]


def _has_pingpong(trace: list[int]) -> float:
    for i in range(len(trace) - 2):
        if trace[i] != trace[i + 1] and trace[i + 2] == trace[i]:
            return 1.0
    return 0.0


def _summarize_within_op_4way(rows: list[dict]) -> dict:
    if not rows:
        return {"n": 0, "exact": 0.0, "rho": 0.0, "pairwise_within_op_so": 0.5}
    res: dict = {
        "n": len(rows),
        "exact": float(np.mean([r["exact"] for r in rows])),
        "mae": float(np.mean([r["mae"] for r in rows])),
        "rho": float(np.mean([
            _safe_spearman(
                np.array([r["true"] for r in rows if r["op"] == op], dtype=float),
                np.array([r["pred"] for r in rows if r["op"] == op], dtype=float),
            )
            for op in ("+", "-")
            if sum(1 for r in rows if r["op"] == op) >= 3
        ] or [0.0])),
    }
    so_rows = [r for r in rows if r["size_mode"] == "size_opposed"]
    so_pw = [r["pw_within_op_so"] for r in so_rows if r.get("pw_within_op_so") is not None]
    if so_pw:
        res["exact_so"] = float(np.mean([r["exact"] for r in so_rows]))
        res["pairwise_within_op_so"] = float(np.mean(so_pw))
    return res


def _record_within_op_4way(
    scores: np.ndarray,
    true_c: int,
    size_mode: str,
    oct_ops: list[str],
    opp_idxs: range,
) -> dict:
    """Restrict 8-way E_Sym2Phys Bayes scores to the 4 octuple candidates sharing query operator."""
    true_op = oct_ops[true_c - 1]
    same_op_idxs = [idx for idx, op in enumerate(oct_ops) if op == true_op]
    vals = [(float(scores[idx]), idx + 1) for idx in same_op_idxs]
    e_min = min(v for v, _ in vals)
    tied = [k for v, k in vals if abs(v - e_min) <= TIE_ATOL]
    exact = (1.0 / len(tied)) if true_c in tied else 0.0
    pred_val = float(np.mean(tied))
    mae = float(np.mean([abs(k - true_c) for k in tied]))
    e_true = float(scores[true_c - 1])
    same_op_opp = [idx for idx in same_op_idxs if idx in opp_idxs]
    pw_so = (
        float(np.mean([
            0.5 if abs(e_true - float(scores[k])) <= TIE_ATOL else float(e_true < float(scores[k]))
            for k in same_op_opp
        ]))
        if same_op_opp
        else None
    )
    return {
        "true": true_c,
        "pred": pred_val,
        "op": true_op,
        "size_mode": size_mode,
        "exact": exact,
        "mae": mae,
        "pw_within_op_so": pw_so,
    }


def _expand_eq_ctx(eq_ctx: np.ndarray) -> np.ndarray:
    """Expand [8, 4, H, W, 3] (a, op, b, =) -> [8, 24, H, W, 3] slots 0..5."""
    s0 = np.repeat(eq_ctx[:, 0:1], 4, axis=1)
    s1 = np.repeat(eq_ctx[:, 1:2], 4, axis=1)
    s2 = np.repeat(eq_ctx[:, 2:3], 4, axis=1)
    s3 = np.repeat(eq_ctx[:, 3:4], 12, axis=1)
    return np.concatenate([s0, s1, s2, s3], axis=1).copy()


def _tile_frame(frame: np.ndarray, n_frames: int = 16) -> np.ndarray:
    return np.broadcast_to(frame[None], (n_frames, *frame.shape)).copy()


def run_stage4_audit(man: dict) -> dict:
    """Verify Font A/B disjointness, 11-symbol equal-ink SDF invariants, and object shortcut ceilings."""
    fonts_disjoint = set(FONT_A_FILES).isdisjoint(set(FONT_B_FILES))
    audit_rows = [r for r in man.get("esymarith", []) if r.get("has_op_audit")]
    split_audits: dict[str, dict] = {}
    splits_ok = True
    for fs in ("A", "B"):
        srows = [r for r in audit_rows if r["font_split"] == fs]
        if not srows:
            continue
        inks, syms, l2_toks, l2_plqs = [], [], [], []
        for r in srows:
            for k_idx, v in enumerate(r["glyph_ink_fracs"], start=1):
                inks.append(float(v))
                syms.append(float(k_idx))
            l2_toks.append(float(r["min_l2_tok"]))
            l2_plqs.append(float(r["min_l2_plq"]))
        ink_arr = np.asarray(inks, dtype=float)
        cv = float(ink_arr.std() / max(1e-9, ink_arr.mean())) if len(ink_arr) else 1.0
        corr = abs(float(np.corrcoef(ink_arr, np.asarray(syms))[0, 1])) if len(ink_arr) > 2 and ink_arr.std() > 1e-12 else 0.0
        m_tok = float(np.mean(l2_toks)) if l2_toks else 0.0
        m_plq = float(np.mean(l2_plqs)) if l2_plqs else 0.0
        ok = (cv <= 0.08) and (corr <= 0.12) and (m_tok >= 0.05) and (m_plq >= 0.05)
        splits_ok = splits_ok and ok
        split_audits[f"Font_{fs}"] = {
            "n_items": len(srows),
            "n_symbols": len(srows[0]["glyph_ink_fracs"]) if srows else 0,
            "mean_ink_frac": float(ink_arr.mean()) if len(ink_arr) else 0.0,
            "ink_cv": cv,
            "abs_corr_ink_sym": corr,
            "mean_min_l2_tok": m_tok,
            "mean_min_l2_plq": m_plq,
            "passed": bool(ok),
        }

    phys_proxy = [
        {"N": r["c"], "size_mode": r["size_mode"], "box_obj_area_px": r["box_obj_area_px"], "point_duration_s": r["transfer_duration_s"]}
        for r in man.get("ephysarith", [])
    ]
    s2p_proxy = [
        {"N": r["c"], "size_mode": r["size_mode"], "cand_areas_px": r["cand_areas_px"]}
        for r in man.get("esym2phys", [])
    ]
    obj_audit = run_shortcut_audit(phys_proxy, s2p_proxy)
    return {
        "fonts_disjoint": bool(fonts_disjoint),
        "glyph_splits": split_audits,
        "object_shortcuts": obj_audit,
        "passed": bool(fonts_disjoint and splits_ok and obj_audit["passed"]),
    }


def _summarize_rollout(rows: list[dict], boot: int, seed: int) -> dict:
    if not rows:
        return {"n": 0, "sign_exact": 0.0, "glyph_exact": 0.0}
    se = np.asarray([r["sign_exact"] for r in rows], dtype=float)
    ge = np.asarray([r["glyph_exact"] for r in rows], dtype=float)
    s_preds = np.asarray([r["sign_pred"] for r in rows], dtype=float)
    g_preds = np.asarray([r["glyph_pred"] for r in rows], dtype=float)
    trues = np.asarray([r["true"] for r in rows], dtype=float)
    strata = [(r["true"], r["group"]) for r in rows]
    out: dict = {
        "n": len(rows),
        "sign_exact": float(se.mean()),
        "glyph_exact": float(ge.mean()),
        "sign_mae": float(np.mean(np.abs(s_preds - trues))),
        "glyph_mae": float(np.mean(np.abs(g_preds - trues))),
        "sign_rho": _safe_spearman(trues, s_preds),
        "glyph_rho": _safe_spearman(trues, g_preds),
        "a_dec_acc": float(np.mean([r["a_dec_acc"] for r in rows])),
        "b_dec_acc": float(np.mean([r["b_dec_acc"] for r in rows])),
        "op_dec_acc": float(np.mean([r["op_dec_acc"] for r in rows])),
        "op_dir_dec_acc": float(np.mean([r["op_dir_dec_acc"] for r in rows])),
        "osc_rate": float(np.mean([r["osc"] for r in rows])),
    }
    if "cos_final" in rows[0]:
        out["mean_cos_final"] = float(np.mean([r["cos_final"] for r in rows]))
    if boot > 0:
        out["sign_exact_ci"] = _stratified_boot_ci(rows, strata, lambda xs: np.mean([x["sign_exact"] for x in xs]), boot, seed)
        out["glyph_exact_ci"] = _stratified_boot_ci(rows, strata, lambda xs: np.mean([x["glyph_exact"] for x in xs]), boot, seed + 1)
    return out


def _sym_group_filters() -> list[tuple[str, object]]:
    return [
        ("trained_add", lambda r: r["group"] == "trained_add"),
        ("trained_sub", lambda r: r["group"] == "trained_sub"),
        ("trained_all", lambda r: r["group"] in ("trained_add", "trained_sub")),
        ("heldout_add", lambda r: r["group"] == "heldout_add"),
        ("heldout_sub", lambda r: r["group"] == "heldout_sub"),
        ("heldout_all", lambda r: r["group"] in ("heldout_add", "heldout_sub")),
        ("unseen_add_78_core", lambda r: r["group"] == "unseen_add_78" and (r["a"], r["b"]) in UNSEEN_ADD_78_CORE),
        ("unseen_add_78", lambda r: r["group"] == "unseen_add_78"),
        ("unseen_sub_78", lambda r: r["group"] == "unseen_sub_78"),
    ]


def evaluate_stage4(args) -> dict:
    with open(os.path.join(args.eval_dir, "manifest.json")) as f:
        man = json.load(f)

    sym_items = _stratified_subset(man.get("esymarith", []), args.limit, lambda r: (r["font_split"], r["group"], r["c"]))
    phys_items = _stratified_subset(man.get("ephysarith", []), args.limit, lambda r: (r["size_mode"], r["group"]))
    s2p_items = _stratified_subset(man.get("esym2phys", []), args.limit, lambda r: (r["size_mode"], r["c"]))
    ret_items = _stratified_subset(man.get("eretention", []), args.limit, lambda r: (r["rtype"], r.get("target_end", r.get("k", 0))))

    audit = run_stage4_audit(man)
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

    reader = _EvalReader(args.eval_dir, man)
    try:
        # 1. E_SymArith
        G = enc.grid * enc.grid
        slots_67 = torch.arange(6 * G, 8 * G, device=args.device)
        ctx_0_5 = torch.arange(6 * G, device=args.device).unsqueeze(0)
        tgt_s6 = torch.arange(6 * G, 7 * G, device=args.device).unsqueeze(0)
        tgt_67 = slots_67.unsqueeze(0)
        sym_res: dict[str, dict] = {}
        flip_rows: list[dict] = []
        for fs in ("B", "A"):
            sub_items = [r for r in sym_items if r["font_split"] == fs]
            if not sub_items:
                continue
            method_rows: dict[str, list[dict]] = {
                "oneshot_direct": [], "oneshot_chain": [],
                "counton_trace_direct": [], "counton_trace_chain": [],
                "self_rollout": [], "self_rollout_pure_latent": [],
            }
            for row in sub_items:
                d = reader.load(row["file"])
                true_c, true_a, true_b, true_op = int(row["c"]), int(row["a"]), int(row["b"]), row["op"]
                sm, gm = d["sign_tokens"], d["glyph_tokens"]
                g_cands = _expand_cands(d["glyph_candidates"], 8)
                s_cands = _expand_cands(d["sign_candidates"], 8)
                g_ctx16 = _expand_cands(d["glyph_candidates"], 16)
                act_sym = 1 if true_op == "+" else 2

                P_g_tok, _ = _predict_slots67(g_ctx16, 4, sm, enc, pred, mean, std, args.device, act=0)
                P_pure_tok, _ = _predict_slots67(d["frames_pure"][:24], 6, sm, enc, pred, mean, std, args.device, act=act_sym)
                P_trace_tok, _ = _predict_slots67(d["frames_trace"][:24], 6, sm, enc, pred, mean, std, args.device, act=act_sym)

                es_dir = _score_candidates(
                    [("os", d["frames_pure"][:24], 6), ("tr", d["frames_trace"][:24], 6)],
                    g_cands, gm, enc, tgt, pred, mean, std, args.device, act=act_sym,
                )
                for mkey, arr in (("oneshot_direct", es_dir["os"]["tok"]), ("counton_trace_direct", es_dir["tr"]["tok"])):
                    sc = _tie_scores(arr, true_c, min_val=1)
                    sc.update({"group": row["group"], "a": true_a, "b": true_b})
                    method_rows[mkey].append(sc)
                for mkey, P_x in (("oneshot_chain", P_pure_tok), ("counton_trace_chain", P_trace_tok)):
                    es_ch = (P_x - P_g_tok).pow(2).mean(dim=(1, 2)).cpu().numpy()
                    sc = _tie_scores(es_ch, true_c, min_val=1)
                    sc.update({"group": row["group"], "a": true_a, "b": true_b})
                    method_rows[mkey].append(sc)

                # Autonomous self-rollout: decode a_hat, b_hat, op_hat with zero ground-truth leakage
                a_clip = _tile_frame(d["frames_pure"][0], 16)
                b_clip = _tile_frame(d["frames_pure"][8], 16)
                es_a = _score_candidates([("a", a_clip, 4)], s_cands, sm, enc, tgt, pred, mean, std, args.device, act=0)["a"]["tok"]
                es_b = _score_candidates([("b", b_clip, 4)], s_cands, sm, enc, tgt, pred, mean, std, args.device, act=0)["b"]["tok"]
                a_hat = int(np.argmin(es_a)) + 1
                b_hat = int(np.argmin(es_b)) + 1

                es_op_s = _score_candidates([("op", d["op_probe_frames"], 6)], s_cands, sm, enc, tgt, pred, mean, std, args.device, act=0)["op"]["tok"]
                es_op_g = _score_candidates([("opg", d["op_probe_frames"], 6)], g_cands, gm, enc, tgt, pred, mean, std, args.device, act=0)["opg"]["tok"]
                op_hat = "+" if float(es_op_s[2]) < float(es_op_s[0]) else "-"
                op_dir_hat = "+" if float(es_op_g[2]) < float(es_op_g[0]) else "-"
                act_roll = 1 if op_hat == "+" else 2

                # 2-state initial velocity seed from model's decoded (a_hat, op_hat) only
                if op_hat == "+":
                    hist = [a_hat - 1, a_hat] if a_hat > 1 else [a_hat]
                else:
                    hist = [a_hat + 1, a_hat] if a_hat < 8 else [a_hat]

                s0_fr = d["s0_frame"]
                s_cands_raw = d["sign_candidates"]
                pad0 = [s0_fr] * (6 - len(hist)) + [s_cands_raw[k - 1] for k in hist]
                roll_clip_0 = np.concatenate([_tile_frame(f, 4) for f in pad0], axis=0)

                # Pixel-snapped discrete rollout
                hist_pix = list(hist)
                P_last_tok = None
                for step_i in range(b_hat):
                    tail = hist_pix[-6:]
                    pad = [s0_fr] * (6 - len(tail)) + [s_cands_raw[k - 1] for k in tail]
                    roll_clip = np.concatenate([_tile_frame(f, 4) for f in pad], axis=0)
                    es_step = _score_candidates([("st", roll_clip, 6)], s_cands, sm, enc, tgt, pred, mean, std, args.device, act=act_roll)["st"]["tok"]
                    if step_i == b_hat - 1:
                        P_last_tok, _ = _predict_slots67(roll_clip, 6, sm, enc, pred, mean, std, args.device, act=act_roll)
                    s_next = int(np.argmin(es_step)) + 1
                    hist_pix.append(s_next)

                sign_pred = int(hist_pix[-1])
                es_last_g = (P_last_tok - P_g_tok).pow(2).mean(dim=(1, 2)).cpu().numpy()
                glyph_pred = int(np.argmin(es_last_g)) + 1
                method_rows["self_rollout"].append({
                    "group": row["group"], "a": true_a, "b": true_b, "true": true_c,
                    "sign_pred": sign_pred, "glyph_pred": glyph_pred,
                    "sign_exact": 1.0 if sign_pred == true_c else 0.0,
                    "glyph_exact": 1.0 if glyph_pred == true_c else 0.0,
                    "a_dec_acc": 1.0 if a_hat == true_a else 0.0,
                    "b_dec_acc": 1.0 if b_hat == true_b else 0.0,
                    "op_dec_acc": 1.0 if op_hat == true_op else 0.0,
                    "op_dir_dec_acc": 1.0 if op_dir_hat == true_op else 0.0,
                    "osc": _has_pingpong(hist_pix),
                })

                # Pure continuous latent rollout (zero encoder calls & zero clean pixel snap-back after t=0)
                with torch.no_grad():
                    m_sign = torch.from_numpy(np.flatnonzero(sm.reshape(-1))).to(device=args.device, dtype=torch.long)
                    b_s = torch.zeros((8, 3, enc.frames, 128, 128), device=args.device, dtype=torch.float32)
                    b_s[:, :, 24:32] = _prep(s_cands, mean, std, args.device)
                    h_s = tgt(b_s, keep=slots_67.unsqueeze(0).expand(8, -1)).float()
                    T_s6 = F.layer_norm(h_s, (h_s.size(-1),))[:, m_sign]  # [8, M_sp, D]

                    Z_buf = enc(_prep(roll_clip_0, mean, std, args.device))  # [1, 6*G, D]
                    act_t = torch.tensor([act_roll], device=args.device, dtype=torch.long)
                    trace_lat = list(hist)
                    P_lat_last_tok = None
                    cos_final = 0.0
                    for step_i in range(b_hat):
                        if step_i == b_hat - 1:
                            P_67 = pred(Z_buf, ctx_0_5, tgt_67, act=act_t).float()
                            P_next = P_67[:, :G]
                            P_lat_last_tok = torch.cat([P_67[:, m_sign], P_67[:, G + m_sign]], dim=1)
                        else:
                            P_next = pred(Z_buf, ctx_0_5, tgt_s6, act=act_t).float()
                        p_ms = P_next[:, m_sign]
                        es_lat = (p_ms.unsqueeze(1) - T_s6.unsqueeze(0)).pow(2).mean(dim=(2, 3))[0].cpu().numpy()
                        k_lat = int(np.argmin(es_lat))
                        trace_lat.append(k_lat + 1)
                        cos_final = float(F.cosine_similarity(p_ms.reshape(-1), T_s6[k_lat].reshape(-1), dim=0).item())
                        p_norm = F.layer_norm(P_next, (P_next.size(-1),))
                        z_next = (p_norm * enc.norm.weight + enc.norm.bias).to(Z_buf.dtype)
                        Z_buf = torch.cat([Z_buf[:, G:], z_next], dim=1)

                    lat_sign_pred = int(trace_lat[-1])
                    lat_glyph_pred = int(np.argmin((P_lat_last_tok - P_g_tok).pow(2).mean(dim=(1, 2)).cpu().numpy())) + 1
                    method_rows["self_rollout_pure_latent"].append({
                        "group": row["group"], "a": true_a, "b": true_b, "true": true_c,
                        "sign_pred": lat_sign_pred, "glyph_pred": lat_glyph_pred,
                        "sign_exact": 1.0 if lat_sign_pred == true_c else 0.0,
                        "glyph_exact": 1.0 if lat_glyph_pred == true_c else 0.0,
                        "a_dec_acc": 1.0 if a_hat == true_a else 0.0,
                        "b_dec_acc": 1.0 if b_hat == true_b else 0.0,
                        "op_dec_acc": 1.0 if op_hat == true_op else 0.0,
                        "op_dir_dec_acc": 1.0 if op_dir_hat == true_op else 0.0,
                        "osc": _has_pingpong(trace_lat),
                        "cos_final": cos_final,
                    })

                    # Causal action-flip check on held-out Font B when model has action conditioning
                    if fs == "B" and getattr(pred, "num_actions", 0) > 0 and row["group"] in ("heldout_add", "heldout_sub") and 2 <= true_a <= 7:
                        probe_seq = [true_a - 1, true_a]
                        pad_p = [s0_fr] * 4 + [s_cands_raw[k - 1] for k in probe_seq]
                        probe_clip = np.concatenate([_tile_frame(f, 4) for f in pad_p], axis=0)
                        e_up = _score_candidates([("u", probe_clip, 6)], s_cands, sm, enc, tgt, pred, mean, std, args.device, act=1)["u"]["tok"]
                        e_dn = _score_candidates([("d", probe_clip, 6)], s_cands, sm, enc, tgt, pred, mean, std, args.device, act=2)["d"]["tok"]
                        ok_up = (int(np.argmin(e_up)) + 1) == (true_a + 1)
                        ok_dn = (int(np.argmin(e_dn)) + 1) == (true_a - 1)
                        flip_rows.append({"up": float(ok_up), "down": float(ok_dn), "both": float(ok_up and ok_dn)})

            fs_out: dict = {}
            gfilters = _sym_group_filters()
            for mkey, rows in method_rows.items():
                if mkey in ("self_rollout", "self_rollout_pure_latent"):
                    fs_out[mkey] = {
                        gname: _summarize_rollout([r for r in rows if pred_fn(r)], args.boot, 100 + idx)
                        for idx, (gname, pred_fn) in enumerate(gfilters)
                    }
                else:
                    fs_out[mkey] = {
                        gname: _summarize_group([r for r in rows if pred_fn(r)], args.boot, seed=200 + idx)
                        for idx, (gname, pred_fn) in enumerate(gfilters)
                    }
            if fs == "B" and flip_rows:
                fs_out["action_flip_probe"] = {
                    "n": len(flip_rows),
                    "step_up_acc": float(np.mean([r["up"] for r in flip_rows])),
                    "step_down_acc": float(np.mean([r["down"] for r in flip_rows])),
                    "both_flip_acc": float(np.mean([r["both"] for r in flip_rows])),
                }
            sym_res[f"Font_{fs}"] = fs_out
        if sym_res:
            result["E_SymArith"] = sym_res

        # 2. E_PhysArith (Font_B)
        if phys_items:
            phys_buckets: dict[str, dict[str, list[dict]]] = {
                "phys2sign": {"routine": [], "nohint": []},
                "phys2sym_chain": {"routine": [], "nohint": []},
            }
            for row in phys_items:
                d = reader.load(row["file"])
                true_c = int(row["c"])
                sm = d["sign_tokens"]
                s_cands = _expand_cands(d["sign_candidates"], 8)
                act_phys = 1 if ("add" in row["group"] or row.get("op") == "+") else 2
                P_g_tok, _ = _predict_slots67(_expand_cands(d["glyph_ctx"], 16), 4, sm, enc, pred, mean, std, args.device, act=0)
                P_rt_tok, _ = _predict_slots67(d["frames"][:24], 6, sm, enc, pred, mean, std, args.device, act=act_phys)
                P_nh_tok, _ = _predict_slots67(d["frames_nohint"][:24], 6, sm, enc, pred, mean, std, args.device, act=0)
                s_sc = {
                    "routine": _score_candidates([("routine", d["frames"][:24], 6)], s_cands, sm, enc, tgt, pred, mean, std, args.device, act=act_phys)["routine"],
                    "nohint": _score_candidates([("nohint", d["frames_nohint"][:24], 6)], s_cands, sm, enc, tgt, pred, mean, std, args.device, act=0)["nohint"],
                }
                for mode_name, P_x in (("routine", P_rt_tok), ("nohint", P_nh_tok)):
                    sc_s = _tie_scores(s_sc[mode_name]["tok"], true_c, min_val=1)
                    sc_s.update({"size_mode": row["size_mode"], "group": row["group"]})
                    phys_buckets["phys2sign"][mode_name].append(sc_s)

                    es_ch = (P_x - P_g_tok).pow(2).mean(dim=(1, 2)).cpu().numpy()
                    sc_c = _tie_scores(es_ch, true_c, min_val=1)
                    sc_c.update({"size_mode": row["size_mode"], "group": row["group"]})
                    phys_buckets["phys2sym_chain"][mode_name].append(sc_c)

            phys_groups = [
                ("trained_add", lambda r: r["group"] == "trained_add"),
                ("trained_sub", lambda r: r["group"] == "trained_sub"),
                ("trained", lambda r: r["group"] in ("trained_add", "trained_sub")),
                ("heldout_add", lambda r: r["group"] == "heldout_add"),
                ("heldout_sub", lambda r: r["group"] == "heldout_sub"),
                ("heldout", lambda r: r["group"] in ("heldout_add", "heldout_sub")),
                ("unseen_add_78", lambda r: r["group"] == "unseen_add_78"),
                ("unseen_sub_78", lambda r: r["group"] == "unseen_sub_78"),
            ]
            phys_out: dict = {}
            for bname, mdict in phys_buckets.items():
                phys_out[bname] = {}
                for mname, rows in mdict.items():
                    summ = _summarize_ecount(rows, args.boot)
                    for gidx, (gname, pfn) in enumerate(phys_groups):
                        summ[gname] = _summarize_group([r for r in rows if pfn(r)], args.boot, seed=300 + gidx)
                    phys_out[bname][mname] = summ
            result["E_PhysArith"] = phys_out

        # 3. E_Sym2Phys (Font_B)
        if s2p_items:
            s2p_bc, s2p_bm, s2p_wop = [], [], []
            s2p_rbc, s2p_rbm, s2p_rwop, s2p_roll_eq_hits = [], [], [], []
            s2p_lbc, s2p_lbm, s2p_lwop, s2p_lat_eq_hits = [], [], [], []
            for row in s2p_items:
                d = reader.load(row["file"])
                true_c = int(row["c"])
                opp_idxs = range(4, 8) if true_c <= 4 else range(0, 4)
                oct_ops = row.get("oct_ops", DEFAULT_OCT_OPS)
                sm = d["sign_tokens"]
                box_cands = _expand_cands(d["box_candidates"], 8)
                eq_clips = _expand_eq_ctx(d["eq_ctx"])
                act_eq = torch.tensor([1 if op == "+" else 2 for op in oct_ops], device=args.device, dtype=torch.long)
                P_box_tok, _ = _predict_slots67(box_cands[:, :4], 1, sm, enc, pred, mean, std, args.device, act=0)
                P_eq_tok, _ = _predict_slots67(eq_clips, 6, sm, enc, pred, mean, std, args.device, act=act_eq)
                M_s2p = (P_box_tok.unsqueeze(1) - P_eq_tok.unsqueeze(0)).pow(2).mean(dim=(2, 3)).cpu().numpy().astype(np.float64)
                c_cent, c_marg = bayes_given_energies(M_s2p, true_c)
                s2p_bc.append(_record_egiven_row(c_cent, true_c, row["size_mode"], opp_idxs))
                s2p_bm.append(_record_egiven_row(c_marg, true_c, row["size_mode"], opp_idxs))
                s2p_wop.append(_record_within_op_4way(c_cent, true_c, row["size_mode"], oct_ops, opp_idxs))

                if "sign_candidates" in d and "digit_1_frame" in d:
                    s_cands = _expand_cands(d["sign_candidates"], 8)
                    s0_fr, s_cands_raw = d["s0_frame"], d["sign_candidates"]
                    d1, d2 = d["digit_1_frame"], d["digit_2_frame"]
                    with torch.no_grad():
                        m_sign = torch.from_numpy(np.flatnonzero(sm.reshape(-1))).to(device=args.device, dtype=torch.long)
                        b_s = torch.zeros((8, 3, enc.frames, 128, 128), device=args.device, dtype=torch.float32)
                        b_s[:, :, 24:32] = _prep(s_cands, mean, std, args.device)
                        h_s = tgt(b_s, keep=slots_67.unsqueeze(0).expand(8, -1)).float()
                        T_s6 = F.layer_norm(h_s, (h_s.size(-1),))[:, m_sign]
                    P_roll_list, P_lat_list = [], []
                    for j in range(8):
                        eq_j = d["eq_ctx"][j]
                        es_a = _score_candidates([("a", _tile_frame(eq_j[0], 16), 4)], s_cands, sm, enc, tgt, pred, mean, std, args.device, act=0)["a"]["tok"]
                        es_b = _score_candidates([("b", _tile_frame(eq_j[2], 16), 4)], s_cands, sm, enc, tgt, pred, mean, std, args.device, act=0)["b"]["tok"]
                        a_hat = int(np.argmin(es_a)) + 1
                        b_hat = int(np.argmin(es_b)) + 1
                        op_probe_j = np.concatenate([
                            _tile_frame(d2, 4), _tile_frame(eq_j[1], 4), _tile_frame(d1, 4), _tile_frame(eq_j[3], 12),
                        ], axis=0)
                        es_op = _score_candidates([("op", op_probe_j, 6)], s_cands, sm, enc, tgt, pred, mean, std, args.device, act=0)["op"]["tok"]
                        op_hat = "+" if float(es_op[2]) < float(es_op[0]) else "-"
                        act_j = 1 if op_hat == "+" else 2
                        if op_hat == "+":
                            hist = [a_hat - 1, a_hat] if a_hat > 1 else [a_hat]
                        else:
                            hist = [a_hat + 1, a_hat] if a_hat < 8 else [a_hat]

                        hist_pix = list(hist)
                        P_last_tok = None
                        for step_i in range(b_hat):
                            tail = hist_pix[-6:]
                            pad = [s0_fr] * (6 - len(tail)) + [s_cands_raw[k - 1] for k in tail]
                            roll_clip = np.concatenate([_tile_frame(f, 4) for f in pad], axis=0)
                            es_step = _score_candidates([("st", roll_clip, 6)], s_cands, sm, enc, tgt, pred, mean, std, args.device, act=act_j)["st"]["tok"]
                            if step_i == b_hat - 1:
                                P_last_tok, _ = _predict_slots67(roll_clip, 6, sm, enc, pred, mean, std, args.device, act=act_j)
                            hist_pix.append(int(np.argmin(es_step)) + 1)
                        P_roll_list.append(P_last_tok)
                        if j == true_c - 1:
                            s2p_roll_eq_hits.append(1.0 if int(hist_pix[-1]) == true_c else 0.0)

                        # Pure continuous latent rollout for candidate equation j
                        with torch.no_grad():
                            pad0 = [s0_fr] * (6 - len(hist)) + [s_cands_raw[k - 1] for k in hist]
                            roll_clip_0 = np.concatenate([_tile_frame(f, 4) for f in pad0], axis=0)
                            Z_buf = enc(_prep(roll_clip_0, mean, std, args.device))
                            act_t = torch.tensor([act_j], device=args.device, dtype=torch.long)
                            lat_last_pred = hist[-1]
                            P_lat_last_tok = None
                            for step_i in range(b_hat):
                                if step_i == b_hat - 1:
                                    P_67 = pred(Z_buf, ctx_0_5, tgt_67, act=act_t).float()
                                    P_next = P_67[:, :G]
                                    P_lat_last_tok = torch.cat([P_67[:, m_sign], P_67[:, G + m_sign]], dim=1)
                                else:
                                    P_next = pred(Z_buf, ctx_0_5, tgt_s6, act=act_t).float()
                                if j == true_c - 1 and step_i == b_hat - 1:
                                    es_lat = (P_next[:, m_sign].unsqueeze(1) - T_s6.unsqueeze(0)).pow(2).mean(dim=(2, 3))[0].cpu().numpy()
                                    lat_last_pred = int(np.argmin(es_lat)) + 1
                                p_norm = F.layer_norm(P_next, (P_next.size(-1),))
                                z_next = (p_norm * enc.norm.weight + enc.norm.bias).to(Z_buf.dtype)
                                Z_buf = torch.cat([Z_buf[:, G:], z_next], dim=1)
                            P_lat_list.append(P_lat_last_tok)
                            if j == true_c - 1:
                                s2p_lat_eq_hits.append(1.0 if lat_last_pred == true_c else 0.0)

                    P_roll_tok = torch.cat(P_roll_list, dim=0)
                    assert P_roll_tok.shape == P_box_tok.shape, (P_roll_tok.shape, P_box_tok.shape)
                    M_roll = (P_box_tok.unsqueeze(1) - P_roll_tok.unsqueeze(0)).pow(2).mean(dim=(2, 3)).cpu().numpy().astype(np.float64)
                    rc_cent, rc_marg = bayes_given_energies(M_roll, true_c)
                    s2p_rbc.append(_record_egiven_row(rc_cent, true_c, row["size_mode"], opp_idxs))
                    s2p_rbm.append(_record_egiven_row(rc_marg, true_c, row["size_mode"], opp_idxs))
                    s2p_rwop.append(_record_within_op_4way(rc_cent, true_c, row["size_mode"], oct_ops, opp_idxs))

                    P_lat_tok = torch.cat(P_lat_list, dim=0)
                    assert P_lat_tok.shape == P_box_tok.shape, (P_lat_tok.shape, P_box_tok.shape)
                    M_lat = (P_box_tok.unsqueeze(1) - P_lat_tok.unsqueeze(0)).pow(2).mean(dim=(2, 3)).cpu().numpy().astype(np.float64)
                    lc_cent, lc_marg = bayes_given_energies(M_lat, true_c)
                    s2p_lbc.append(_record_egiven_row(lc_cent, true_c, row["size_mode"], opp_idxs))
                    s2p_lbm.append(_record_egiven_row(lc_marg, true_c, row["size_mode"], opp_idxs))
                    s2p_lwop.append(_record_within_op_4way(lc_cent, true_c, row["size_mode"], oct_ops, opp_idxs))

            s2p_out: dict = {
                "sym2phys_static_bayes_centered": _summarize_egiven(s2p_bc, args.boot),
                "sym2phys_static_bayes_margin": _summarize_egiven(s2p_bm, args.boot),
                "sym2phys_static_within_op_4way": _summarize_within_op_4way(s2p_wop),
            }
            if s2p_rbc:
                s2p_out.update({
                    "sym2phys_rollout_bayes_centered": _summarize_egiven(s2p_rbc, args.boot),
                    "sym2phys_rollout_bayes_margin": _summarize_egiven(s2p_rbm, args.boot),
                    "sym2phys_rollout_within_op_4way": _summarize_within_op_4way(s2p_rwop),
                    "sym2phys_rollout_eq_exact": float(np.mean(s2p_roll_eq_hits)),
                    "sym2phys_pure_latent_bayes_centered": _summarize_egiven(s2p_lbc, args.boot),
                    "sym2phys_pure_latent_bayes_margin": _summarize_egiven(s2p_lbm, args.boot),
                    "sym2phys_pure_latent_within_op_4way": _summarize_within_op_4way(s2p_lwop),
                    "sym2phys_pure_latent_eq_exact": float(np.mean(s2p_lat_eq_hits)),
                })
            result["E_Sym2Phys"] = s2p_out

        # 4. E_Retention
        if ret_items:
            ret_buckets: dict[str, list[dict]] = {"list_fwd": [], "list_bwd": [], "S2G_B": [], "G2S_B": []}
            for row in ret_items:
                d = reader.load(row["file"])
                rt = row["rtype"]
                if rt in ("list_fwd", "list_bwd"):
                    te = int(row["target_end"])
                    act_r = 1 if rt == "list_fwd" else 2
                    es = _score_candidates(
                        [(rt, d["frames"][:24], 6)], _expand_cands(d["sign_candidates"], 8),
                        d["sign_tokens"], enc, tgt, pred, mean, std, args.device, act=act_r,
                    )[rt]["tok"]
                    ret_buckets[rt].append(_tie_scores(es, te, min_val=1))
                elif rt == "s2g_b":
                    es = _score_candidates(
                        [(rt, d["frames"][:16], 4)], _expand_cands(d["glyph_candidates"], 8),
                        d["glyph_tokens"], enc, tgt, pred, mean, std, args.device, act=0,
                    )[rt]["tok"]
                    ret_buckets["S2G_B"].append(_tie_scores(es, int(row["k"]), min_val=1))
                else:
                    es = _score_candidates(
                        [(rt, d["frames"][:16], 4)], _expand_cands(d["sign_candidates"], 8),
                        d["sign_tokens"], enc, tgt, pred, mean, std, args.device, act=0,
                    )[rt]["tok"]
                    ret_buckets["G2S_B"].append(_tie_scores(es, int(row["k"]), min_val=1))

            result["E_Retention"] = {
                "list_fwd": {
                    "overall": _summarize_group(ret_buckets["list_fwd"], args.boot, seed=400),
                    "S_2_6": _summarize_group([r for r in ret_buckets["list_fwd"] if r["true"] <= 6], args.boot, seed=401),
                    "S_7_8": _summarize_group([r for r in ret_buckets["list_fwd"] if r["true"] >= 7], args.boot, seed=402),
                },
                "list_bwd": {
                    "overall": _summarize_group(ret_buckets["list_bwd"], args.boot, seed=410),
                    "S_1": _summarize_group([r for r in ret_buckets["list_bwd"] if r["true"] == 1], args.boot, seed=411),
                    "S_2_6": _summarize_group([r for r in ret_buckets["list_bwd"] if 2 <= r["true"] <= 6], args.boot, seed=412),
                    "S_7": _summarize_group([r for r in ret_buckets["list_bwd"] if r["true"] == 7], args.boot, seed=413),
                },
                "S2G_B": _summarize_group(ret_buckets["S2G_B"], args.boot, seed=420),
                "G2S_B": _summarize_group(ret_buckets["G2S_B"], args.boot, seed=421),
            }
        result["elapsed_s"] = round(time.monotonic() - t0, 2)
        return result
    finally:
        reader.close()


def main():
    ap = argparse.ArgumentParser(prog="eval_stage4")
    ap.add_argument("--run", default="")
    ap.add_argument("--weights", default="weights_025000.pt")
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="")
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--audit-only", action="store_true")
    a = ap.parse_args()

    res = evaluate_stage4(a)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)

    sa = res["shortcut_audit"]
    osub = sa.get("object_shortcuts", {})
    gs = sa.get("glyph_splits", {})
    if gs and osub:
        ga, gb = gs.get("Font_A", {}), gs.get("Font_B", {})
        print(f"[stage4-audit] fonts_disjoint={sa['fonts_disjoint']} "
              f"FontA(cv={ga.get('ink_cv', 0.0):.3f},corr={ga.get('abs_corr_ink_sym', 0.0):.3f},l2tok={ga.get('mean_min_l2_tok', 0.0):.3f}) "
              f"FontB(cv={gb.get('ink_cv', 0.0):.3f},corr={gb.get('abs_corr_ink_sym', 0.0):.3f},l2tok={gb.get('mean_min_l2_tok', 0.0):.3f}) "
              f"obj(ec={osub.get('ecount_area_size_opposed_acc', 0.0):.3f},eg={osub.get('egiven_area_size_opposed_acc', 0.0):.3f},"
              f"dur={osub.get('ecount_duration_corr_N', 0.0):.3f},inv={osub.get('egiven_size_opposed_strict_inversion_rate', 0.0):.3f}) "
              f"passed={sa['passed']}")
    if not a.audit_only:
        s2p_d = res.get("E_Sym2Phys", {})
        s2p = s2p_d.get("sym2phys_static_bayes_centered", {}).get("N_1_6", {}).get("exact", float("nan"))
        s2p_r = s2p_d.get("sym2phys_rollout_bayes_centered", {}).get("N_1_6", {}).get("exact", float("nan"))
        s2p_lat = s2p_d.get("sym2phys_pure_latent_bayes_centered", {}).get("N_1_6", {}).get("exact", float("nan"))
        s2p_wop = s2p_d.get("sym2phys_static_within_op_4way", {}).get("exact", float("nan"))
        s2p_pw = s2p_d.get("sym2phys_static_within_op_4way", {}).get("pairwise_within_op_so", float("nan"))
        sb = res.get("E_SymArith", {}).get("Font_B", {})
        if sb:
            ha_ch = sb["oneshot_chain"]["heldout_all"]["exact"]
            u78_ch = sb["oneshot_chain"]["unseen_add_78_core"]["exact"]
            r_ha = sb["self_rollout"]["heldout_all"]["sign_exact"]
            r_u78 = sb["self_rollout"]["unseen_add_78_core"]["sign_exact"]
            r_ug = sb["self_rollout"]["unseen_add_78_core"]["glyph_exact"]
            r_lat = sb.get("self_rollout_pure_latent", {}).get("heldout_all", {}).get("sign_exact", float("nan"))
            pa = res.get("E_PhysArith", {}).get("phys2sym_chain", {}).get("routine", {}).get("overall", {}).get("exact", float("nan"))
            print(f"[stage4-eval {res['name']} step={res['step']}] "
                  f"Sym(B held_ch={ha_ch:.3f},u78_ch={u78_ch:.3f},roll_held={r_ha:.3f},lat_held={r_lat:.3f},roll_u78_s={r_u78:.3f}/g={r_ug:.3f}) | "
                  f"Phys2Sym={pa:.3f} Sym2Phys(1-6)={s2p:.3f} roll={s2p_r:.3f} lat={s2p_lat:.3f} | wop4={s2p_wop:.3f} pw_so={s2p_pw:.3f} in {res['elapsed_s']:.1f}s")
        else:
            s2p_lat_wop = s2p_d.get("sym2phys_pure_latent_within_op_4way", {}).get("exact", float("nan"))
            s2p_lat_pw = s2p_d.get("sym2phys_pure_latent_within_op_4way", {}).get("pairwise_within_op_so", float("nan"))
            print(f"[stage4-eval {res['name']} step={res['step']}] "
                  f"Sym2Phys_v3(1-6={s2p:.3f},roll={s2p_r:.3f},lat={s2p_lat:.3f},wop4={s2p_wop:.3f}/pw_so={s2p_pw:.3f},"
                  f"lat_wop4={s2p_lat_wop:.3f}/lat_pw_so={s2p_lat_pw:.3f}) in {res['elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()
