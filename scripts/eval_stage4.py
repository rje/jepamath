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

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from eval_stage2 import (  # noqa: E402
    _load_model, _record_egiven_row, _safe_spearman, _score_candidates,
    _stratified_boot_ci, _stratified_subset, _summarize_ecount, _summarize_egiven,
    _summarize_group, _tie_scores, bayes_given_energies, run_shortcut_audit,
)
from eval_stage3 import _EvalReader, _expand_cands, _predict_slots67  # noqa: E402
from jepaeval.vjepa import IMAGENET_MEAN, IMAGENET_STD  # noqa: E402
from jepagen.glyph_fonts import FONT_A_FILES, FONT_B_FILES  # noqa: E402

UNSEEN_ADD_78_CORE = {(2, 5), (3, 4), (4, 3), (5, 2), (3, 5), (4, 4), (5, 3)}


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
    audit_rows = [r for r in man["esymarith"] if r.get("has_op_audit")]
    split_audits: dict[str, dict] = {}
    splits_ok = True
    for fs in ("A", "B"):
        srows = [r for r in audit_rows if r["font_split"] == fs]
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
        for r in man["ephysarith"]
    ]
    s2p_proxy = [
        {"N": r["c"], "size_mode": r["size_mode"], "cand_areas_px": r["cand_areas_px"]}
        for r in man["esym2phys"]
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
    }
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

    sym_items = _stratified_subset(man["esymarith"], args.limit, lambda r: (r["font_split"], r["group"], r["c"]))
    phys_items = _stratified_subset(man["ephysarith"], args.limit, lambda r: (r["size_mode"], r["group"]))
    s2p_items = _stratified_subset(man["esym2phys"], args.limit, lambda r: (r["size_mode"], r["c"]))
    ret_items = _stratified_subset(man["eretention"], args.limit, lambda r: (r["rtype"], r.get("target_end", r.get("k", 0))))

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
        sym_res: dict[str, dict] = {}
        for fs in ("B", "A"):
            sub_items = [r for r in sym_items if r["font_split"] == fs]
            if not sub_items:
                continue
            method_rows: dict[str, list[dict]] = {
                "oneshot_direct": [], "oneshot_chain": [],
                "counton_trace_direct": [], "counton_trace_chain": [],
                "self_rollout": [],
            }
            for row in sub_items:
                d = reader.load(row["file"])
                true_c, true_a, true_b, true_op = int(row["c"]), int(row["a"]), int(row["b"]), row["op"]
                sm, gm = d["sign_tokens"], d["glyph_tokens"]
                g_cands = _expand_cands(d["glyph_candidates"], 8)
                s_cands = _expand_cands(d["sign_candidates"], 8)
                g_ctx16 = _expand_cands(d["glyph_candidates"], 16)

                P_g_tok, _ = _predict_slots67(g_ctx16, 4, sm, enc, pred, mean, std, args.device)
                P_pure_tok, _ = _predict_slots67(d["frames_pure"][:24], 6, sm, enc, pred, mean, std, args.device)
                P_trace_tok, _ = _predict_slots67(d["frames_trace"][:24], 6, sm, enc, pred, mean, std, args.device)

                es_dir = _score_candidates(
                    [("os", d["frames_pure"][:24], 6), ("tr", d["frames_trace"][:24], 6)],
                    g_cands, gm, enc, tgt, pred, mean, std, args.device,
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
                es_a = _score_candidates([("a", a_clip, 4)], s_cands, sm, enc, tgt, pred, mean, std, args.device)["a"]["tok"]
                es_b = _score_candidates([("b", b_clip, 4)], s_cands, sm, enc, tgt, pred, mean, std, args.device)["b"]["tok"]
                a_hat = int(np.argmin(es_a)) + 1
                b_hat = int(np.argmin(es_b)) + 1

                es_op_s = _score_candidates([("op", d["op_probe_frames"], 6)], s_cands, sm, enc, tgt, pred, mean, std, args.device)["op"]["tok"]
                es_op_g = _score_candidates([("opg", d["op_probe_frames"], 6)], g_cands, gm, enc, tgt, pred, mean, std, args.device)["opg"]["tok"]
                op_hat = "+" if float(es_op_s[2]) < float(es_op_s[0]) else "-"
                op_dir_hat = "+" if float(es_op_g[2]) < float(es_op_g[0]) else "-"

                # 2-state initial velocity seed from model's decoded (a_hat, op_hat) only
                if op_hat == "+":
                    hist = [a_hat - 1, a_hat] if a_hat > 1 else [a_hat]
                else:
                    hist = [a_hat + 1, a_hat] if a_hat < 8 else [a_hat]

                s0_fr = d["s0_frame"]
                s_cands_raw = d["sign_candidates"]
                P_last_tok = None
                for step_i in range(b_hat):
                    tail = hist[-6:]
                    pad = [s0_fr] * (6 - len(tail)) + [s_cands_raw[k - 1] for k in tail]
                    roll_clip = np.concatenate([_tile_frame(f, 4) for f in pad], axis=0)
                    es_step = _score_candidates([("st", roll_clip, 6)], s_cands, sm, enc, tgt, pred, mean, std, args.device)["st"]["tok"]
                    if step_i == b_hat - 1:
                        P_last_tok, _ = _predict_slots67(roll_clip, 6, sm, enc, pred, mean, std, args.device)
                    s_next = int(np.argmin(es_step)) + 1
                    hist.append(s_next)

                sign_pred = int(hist[-1])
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
                })

            fs_out: dict = {}
            gfilters = _sym_group_filters()
            for mkey, rows in method_rows.items():
                if mkey == "self_rollout":
                    fs_out[mkey] = {
                        gname: _summarize_rollout([r for r in rows if pred_fn(r)], args.boot, 100 + idx)
                        for idx, (gname, pred_fn) in enumerate(gfilters)
                    }
                else:
                    fs_out[mkey] = {
                        gname: _summarize_group([r for r in rows if pred_fn(r)], args.boot, seed=200 + idx)
                        for idx, (gname, pred_fn) in enumerate(gfilters)
                    }
            sym_res[f"Font_{fs}"] = fs_out
        result["E_SymArith"] = sym_res

        # 2. E_PhysArith (Font_B)
        phys_buckets: dict[str, dict[str, list[dict]]] = {
            "phys2sign": {"routine": [], "nohint": []},
            "phys2sym_chain": {"routine": [], "nohint": []},
        }
        for row in phys_items:
            d = reader.load(row["file"])
            true_c = int(row["c"])
            sm = d["sign_tokens"]
            s_cands = _expand_cands(d["sign_candidates"], 8)
            P_g_tok, _ = _predict_slots67(_expand_cands(d["glyph_ctx"], 16), 4, sm, enc, pred, mean, std, args.device)
            P_rt_tok, _ = _predict_slots67(d["frames"][:24], 6, sm, enc, pred, mean, std, args.device)
            P_nh_tok, _ = _predict_slots67(d["frames_nohint"][:24], 6, sm, enc, pred, mean, std, args.device)
            s_sc = _score_candidates(
                [("routine", d["frames"][:24], 6), ("nohint", d["frames_nohint"][:24], 6)],
                s_cands, sm, enc, tgt, pred, mean, std, args.device,
            )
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
        s2p_bc, s2p_bm = [], []
        s2p_rbc, s2p_rbm, s2p_roll_eq_hits = [], [], []
        for row in s2p_items:
            d = reader.load(row["file"])
            true_c = int(row["c"])
            opp_idxs = range(4, 8) if true_c <= 4 else range(0, 4)
            sm = d["sign_tokens"]
            box_cands = _expand_cands(d["box_candidates"], 8)
            eq_clips = _expand_eq_ctx(d["eq_ctx"])
            P_box_tok, _ = _predict_slots67(box_cands[:, :4], 1, sm, enc, pred, mean, std, args.device)
            P_eq_tok, _ = _predict_slots67(eq_clips, 6, sm, enc, pred, mean, std, args.device)
            M_s2p = (P_box_tok.unsqueeze(1) - P_eq_tok.unsqueeze(0)).pow(2).mean(dim=(2, 3)).cpu().numpy().astype(np.float64)
            c_cent, c_marg = bayes_given_energies(M_s2p, true_c)
            s2p_bc.append(_record_egiven_row(c_cent, true_c, row["size_mode"], opp_idxs))
            s2p_bm.append(_record_egiven_row(c_marg, true_c, row["size_mode"], opp_idxs))

            if "sign_candidates" in d and "digit_1_frame" in d:
                s_cands = _expand_cands(d["sign_candidates"], 8)
                s0_fr, s_cands_raw = d["s0_frame"], d["sign_candidates"]
                d1, d2 = d["digit_1_frame"], d["digit_2_frame"]
                P_roll_list = []
                for j in range(8):
                    eq_j = d["eq_ctx"][j]
                    es_a = _score_candidates([("a", _tile_frame(eq_j[0], 16), 4)], s_cands, sm, enc, tgt, pred, mean, std, args.device)["a"]["tok"]
                    es_b = _score_candidates([("b", _tile_frame(eq_j[2], 16), 4)], s_cands, sm, enc, tgt, pred, mean, std, args.device)["b"]["tok"]
                    a_hat = int(np.argmin(es_a)) + 1
                    b_hat = int(np.argmin(es_b)) + 1
                    op_probe_j = np.concatenate([
                        _tile_frame(d2, 4), _tile_frame(eq_j[1], 4), _tile_frame(d1, 4), _tile_frame(eq_j[3], 12),
                    ], axis=0)
                    es_op = _score_candidates([("op", op_probe_j, 6)], s_cands, sm, enc, tgt, pred, mean, std, args.device)["op"]["tok"]
                    op_hat = "+" if float(es_op[2]) < float(es_op[0]) else "-"
                    if op_hat == "+":
                        hist = [a_hat - 1, a_hat] if a_hat > 1 else [a_hat]
                    else:
                        hist = [a_hat + 1, a_hat] if a_hat < 8 else [a_hat]
                    P_last_tok = None
                    for step_i in range(b_hat):
                        tail = hist[-6:]
                        pad = [s0_fr] * (6 - len(tail)) + [s_cands_raw[k - 1] for k in tail]
                        roll_clip = np.concatenate([_tile_frame(f, 4) for f in pad], axis=0)
                        es_step = _score_candidates([("st", roll_clip, 6)], s_cands, sm, enc, tgt, pred, mean, std, args.device)["st"]["tok"]
                        if step_i == b_hat - 1:
                            P_last_tok, _ = _predict_slots67(roll_clip, 6, sm, enc, pred, mean, std, args.device)
                        hist.append(int(np.argmin(es_step)) + 1)
                    P_roll_list.append(P_last_tok)
                    if j == true_c - 1:
                        s2p_roll_eq_hits.append(1.0 if int(hist[-1]) == true_c else 0.0)
                P_roll_tok = torch.cat(P_roll_list, dim=0)
                assert P_roll_tok.shape == P_box_tok.shape, (P_roll_tok.shape, P_box_tok.shape)
                M_roll = (P_box_tok.unsqueeze(1) - P_roll_tok.unsqueeze(0)).pow(2).mean(dim=(2, 3)).cpu().numpy().astype(np.float64)
                rc_cent, rc_marg = bayes_given_energies(M_roll, true_c)
                s2p_rbc.append(_record_egiven_row(rc_cent, true_c, row["size_mode"], opp_idxs))
                s2p_rbm.append(_record_egiven_row(rc_marg, true_c, row["size_mode"], opp_idxs))

        s2p_out: dict = {
            "sym2phys_static_bayes_centered": _summarize_egiven(s2p_bc, args.boot),
            "sym2phys_static_bayes_margin": _summarize_egiven(s2p_bm, args.boot),
        }
        if s2p_rbc:
            s2p_out.update({
                "sym2phys_rollout_bayes_centered": _summarize_egiven(s2p_rbc, args.boot),
                "sym2phys_rollout_bayes_margin": _summarize_egiven(s2p_rbm, args.boot),
                "sym2phys_rollout_eq_exact": float(np.mean(s2p_roll_eq_hits)),
            })
        result["E_Sym2Phys"] = s2p_out

        # 4. E_Retention
        ret_buckets: dict[str, list[dict]] = {"list_fwd": [], "list_bwd": [], "S2G_B": [], "G2S_B": []}
        for row in ret_items:
            d = reader.load(row["file"])
            rt = row["rtype"]
            if rt in ("list_fwd", "list_bwd"):
                te = int(row["target_end"])
                es = _score_candidates(
                    [(rt, d["frames"][:24], 6)], _expand_cands(d["sign_candidates"], 8),
                    d["sign_tokens"], enc, tgt, pred, mean, std, args.device,
                )[rt]["tok"]
                ret_buckets[rt].append(_tie_scores(es, te, min_val=1))
            elif rt == "s2g_b":
                es = _score_candidates(
                    [(rt, d["frames"][:16], 4)], _expand_cands(d["glyph_candidates"], 8),
                    d["glyph_tokens"], enc, tgt, pred, mean, std, args.device,
                )[rt]["tok"]
                ret_buckets["S2G_B"].append(_tie_scores(es, int(row["k"]), min_val=1))
            else:
                es = _score_candidates(
                    [(rt, d["frames"][:16], 4)], _expand_cands(d["sign_candidates"], 8),
                    d["sign_tokens"], enc, tgt, pred, mean, std, args.device,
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
    osub = sa["object_shortcuts"]
    ga, gb = sa["glyph_splits"]["Font_A"], sa["glyph_splits"]["Font_B"]
    print(f"[stage4-audit] fonts_disjoint={sa['fonts_disjoint']} "
          f"FontA(cv={ga['ink_cv']:.3f},corr={ga['abs_corr_ink_sym']:.3f},l2tok={ga['mean_min_l2_tok']:.3f}) "
          f"FontB(cv={gb['ink_cv']:.3f},corr={gb['abs_corr_ink_sym']:.3f},l2tok={gb['mean_min_l2_tok']:.3f}) "
          f"obj(ec={osub['ecount_area_size_opposed_acc']:.3f},eg={osub['egiven_area_size_opposed_acc']:.3f},"
          f"dur={osub['ecount_duration_corr_N']:.3f},inv={osub['egiven_size_opposed_strict_inversion_rate']:.3f}) "
          f"passed={sa['passed']}")
    if not a.audit_only:
        sb = res["E_SymArith"]["Font_B"]
        ha_ch = sb["oneshot_chain"]["heldout_all"]["exact"]
        u78_ch = sb["oneshot_chain"]["unseen_add_78_core"]["exact"]
        r_ha = sb["self_rollout"]["heldout_all"]["sign_exact"]
        r_u78 = sb["self_rollout"]["unseen_add_78_core"]["sign_exact"]
        r_ug = sb["self_rollout"]["unseen_add_78_core"]["glyph_exact"]
        pa = res["E_PhysArith"]["phys2sym_chain"]["routine"]["overall"]["exact"]
        s2p = res["E_Sym2Phys"]["sym2phys_static_bayes_centered"]["N_1_6"]["exact"]
        s2p_r = res["E_Sym2Phys"].get("sym2phys_rollout_bayes_centered", {}).get("N_1_6", {}).get("exact", float("nan"))
        print(f"[stage4-eval {res['name']} step={res['step']}] "
              f"Sym(B held_ch={ha_ch:.3f},u78_ch={u78_ch:.3f},roll_held={r_ha:.3f},roll_u78_s={r_u78:.3f}/g={r_ug:.3f}) | "
              f"Phys2Sym={pa:.3f} Sym2Phys(1-6)={s2p:.3f} Sym2Phys_roll(1-6)={s2p_r:.3f} in {res['elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()
