"""Stage 3 evaluation suite & shortcut/equal-ink audit (Written Numeral Glyphs & Latent Chaining).

Reads packed `stage3_eval_128.tar` (or loose `items/*.npz`) and scores Stage-2/Stage-3 JEPA
checkpoints across:
  1. E_Sign2Glyph / E_Glyph2Sign (Font A & held-out Font B)
  2. E_WrittenCount (latent_chain, direct_1hop, stage2_retain)
  3. E_WrittenGiveN (latent_chain_static_bayes, latent_chain_counted_given, direct_1hop_transfer/pure/bayes)
  4. E_GlyphList (latent_chain_list2glyph, direct_1hop_glyph_list, stage2_elist_retain)
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
import tarfile
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from eval_stage2 import (  # noqa: E402
    _load_model, _prep, _record_egiven_row, _score_candidates, _score_given_bayes,
    _stratified_subset, _summarize_ecount, _summarize_egiven, _summarize_group,
    _tie_scores, bayes_given_energies, run_shortcut_audit,
)
from jepaeval.vjepa import IMAGENET_MEAN, IMAGENET_STD  # noqa: E402
from jepagen.glyph_fonts import FONT_A_FILES, FONT_B_FILES  # noqa: E402


class _EvalReader:
    """Random-access loader supporting both unpacked directories and single-file .tar archives."""

    def __init__(self, eval_dir: str, man: dict):
        self.eval_dir = eval_dir
        archive = man.get("archive", "stage3_eval_128.tar")
        tar_path = os.path.join(eval_dir, archive) if archive else ""
        self.tf = tarfile.open(tar_path, "r") if (tar_path and os.path.isfile(tar_path)) else None
        self.members = {m.name: m for m in self.tf.getmembers()} if self.tf is not None else {}

    def load(self, rel_path: str) -> dict[str, np.ndarray]:
        if self.tf is not None:
            raw = self.tf.extractfile(self.members[rel_path]).read()
            with np.load(io.BytesIO(raw)) as z:
                return {k: z[k] for k in z.files}
        with np.load(os.path.join(self.eval_dir, rel_path)) as z:
            return {k: z[k] for k in z.files}

    def close(self) -> None:
        if self.tf is not None:
            self.tf.close()
            self.tf = None


def _expand_cands(arr: np.ndarray, n_frames: int = 8) -> np.ndarray:
    """Accept compact [K, H, W, 3] or full [K, T, H, W, 3] and expand to writable [K, n_frames, H, W, 3]."""
    if arr.ndim == 4:
        return np.broadcast_to(arr[:, None], (arr.shape[0], n_frames, arr.shape[1], arr.shape[2], arr.shape[3])).copy()
    if arr.ndim == 5 and arr.shape[1] != n_frames:
        return np.broadcast_to(arr[:, :1], (arr.shape[0], n_frames, arr.shape[2], arr.shape[3], arr.shape[4])).copy()
    return arr


@torch.no_grad()
def _predict_slots67(
    ctx_frames: np.ndarray,
    n_ctx_slots: int,
    spatial_mask: np.ndarray,
    enc,
    pred,
    mean: torch.Tensor,
    std: torch.Tensor,
    device: str,
    act: int | torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run ctx_frames ([T, H, W, 3] or [B, T, H, W, 3]) -> (tok [B, 2*M_sp, D], pool [B, 2, D]) in slots 6..7."""
    G = enc.grid * enc.grid
    N_TOK = enc.slots * G
    flat_m = np.flatnonzero(spatial_mask.reshape(-1))
    M_sp = len(flat_m)
    m_t = torch.from_numpy(flat_m).to(device=device, dtype=torch.long)
    rel_idx = torch.cat([m_t, m_t + G])

    arr = ctx_frames[None] if ctx_frames.ndim == 4 else ctx_frames
    B = arr.shape[0]
    n_ctx = n_ctx_slots * G
    z = enc(_prep(arr, mean, std, device))
    ctx_idx = torch.arange(n_ctx, device=device).unsqueeze(0).expand(B, -1)
    tgt_idx = torch.arange(n_ctx, N_TOK, device=device).unsqueeze(0).expand(B, -1)
    act_t = None
    if act is not None:
        act_t = torch.full((B,), int(act), device=device, dtype=torch.long) if isinstance(act, int) else act
    off = 6 * G - n_ctx
    P_tok = pred(z, ctx_idx, tgt_idx, act=act_t).float()[:, off + rel_idx]  # [B, 2*M_sp, D]
    P_pool = P_tok.view(B, 2, M_sp, -1).mean(dim=2)  # [B, 2, D]
    return P_tok, P_pool


def run_stage3_audit(man: dict) -> dict:
    """Verify Font A/B disjointness, equal-ink glyph invariants, L2 separability, and object shortcut ceilings."""
    fonts_disjoint = set(FONT_A_FILES).isdisjoint(set(FONT_B_FILES))
    pair_rows = man["esign2glyph"] + man["eglyph2sign"]
    split_audits: dict[str, dict] = {}
    splits_ok = True
    for fs in ("A", "B"):
        srows = [r for r in pair_rows if r["font_split"] == fs]
        inks, ks = [], []
        l2_toks, l2_plqs = [], []
        for r in srows:
            for k_idx, v in enumerate(r["glyph_ink_fracs"], start=1):
                inks.append(float(v))
                ks.append(float(k_idx))
            l2_toks.append(float(r["min_l2_tok"]))
            l2_plqs.append(float(r["min_l2_plq"]))
        ink_arr = np.asarray(inks, dtype=float)
        cv = float(ink_arr.std() / max(1e-9, ink_arr.mean())) if len(ink_arr) else 1.0
        corr = abs(float(np.corrcoef(ink_arr, np.asarray(ks))[0, 1])) if len(ink_arr) > 2 and ink_arr.std() > 1e-12 else 0.0
        m_tok = float(np.mean(l2_toks)) if l2_toks else 0.0
        m_plq = float(np.mean(l2_plqs)) if l2_plqs else 0.0
        ok = (cv < 0.08) and (corr < 0.15) and (m_tok > 0.10) and (m_plq > 0.10)
        splits_ok = splits_ok and ok
        split_audits[f"Font_{fs}"] = {
            "n_items": len(srows), "mean_ink_frac": float(ink_arr.mean()) if len(ink_arr) else 0.0,
            "ink_cv": cv, "abs_corr_ink_k": corr,
            "mean_min_l2_tok": m_tok, "mean_min_l2_plq": m_plq, "passed": bool(ok),
        }

    obj_audit = run_shortcut_audit(man["ewrittencount"], man["ewrittengiven"])
    return {
        "fonts_disjoint": bool(fonts_disjoint),
        "glyph_splits": split_audits,
        "object_shortcuts": obj_audit,
        "passed": bool(fonts_disjoint and splits_ok and obj_audit["passed"]),
    }


def _summarize_by_font(rows: list[dict], boot: int, seed_base: int) -> dict:
    out: dict = {}
    for fs in ("A", "B"):
        sub = [r for r in rows if r["font_split"] == fs]
        if not sub:
            continue
        out[f"Font_{fs}"] = {
            "overall": _summarize_group(sub, boot, seed=seed_base),
            "N_1_6": _summarize_group([r for r in sub if r["true"] <= 6], boot, seed=seed_base + 2),
            "N_7_8": _summarize_group([r for r in sub if r["true"] >= 7], boot, seed=seed_base + 4),
        }
    return out


def evaluate_stage3(args) -> dict:
    with open(os.path.join(args.eval_dir, "manifest.json")) as f:
        man = json.load(f)

    s2g_items = _stratified_subset(man["esign2glyph"], args.limit, lambda r: (r["font_split"], r["k"]))
    g2s_items = _stratified_subset(man["eglyph2sign"], args.limit, lambda r: (r["font_split"], r["k"]))
    wc_items = _stratified_subset(man["ewrittencount"], args.limit, lambda r: (r["font_split"], r["N"], r["size_mode"]))
    wg_items = _stratified_subset(man["ewrittengiven"], args.limit, lambda r: (r["font_split"], r["N"], r["size_mode"]))
    gl_items = _stratified_subset(man["eglyphlist"], args.limit, lambda r: r["target_end"])

    audit = run_stage3_audit({
        "esign2glyph": s2g_items, "eglyph2sign": g2s_items,
        "ewrittencount": wc_items, "ewrittengiven": wg_items,
    })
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
        # 1. E_Sign2Glyph & E_Glyph2Sign
        s2g_rows, g2s_rows = [], []
        for row in s2g_items:
            d = reader.load(row["file"])
            es = _score_candidates(
                [("s2g", d["frames"][:16], 4)], _expand_cands(d["glyph_candidates"], 8),
                d["glyph_tokens"], enc, tgt, pred, mean, std, args.device,
            )["s2g"]["tok"]
            sc = _tie_scores(es, row["k"], min_val=1)
            sc["font_split"] = row["font_split"]
            s2g_rows.append(sc)
        for row in g2s_items:
            d = reader.load(row["file"])
            es = _score_candidates(
                [("g2s", d["frames"][:16], 4)], _expand_cands(d["sign_candidates"], 8),
                d["sign_tokens"], enc, tgt, pred, mean, std, args.device,
            )["g2s"]["tok"]
            sc = _tie_scores(es, row["k"], min_val=1)
            sc["font_split"] = row["font_split"]
            g2s_rows.append(sc)
        result["E_Sign2Glyph"] = _summarize_by_font(s2g_rows, args.boot, 100)
        result["E_Glyph2Sign"] = _summarize_by_font(g2s_rows, args.boot, 200)

        # 2. E_WrittenCount (latent_chain, direct_1hop, stage2_retain) + cache Font-B chains for counted Give-N
        wc_res: dict[str, dict] = {}
        fontb_count_cache: dict[tuple[str, int], list[np.ndarray]] = {}
        for fs in ("B", "A"):
            sub_items = [r for r in wc_items if r["font_split"] == fs]
            if not sub_items:
                continue
            buckets: dict[str, dict[str, list[dict]]] = {
                "latent_chain": {"routine": [], "nohint": [], "static": []},
                "direct_1hop": {"routine": [], "nohint": [], "static": []},
                "stage2_retain": {"routine": [], "nohint": [], "static": []},
            }
            for row in sub_items:
                d = reader.load(row["file"])
                sm, gm = d["sign_tokens"], d["glyph_tokens"]
                P_g_tok, _ = _predict_slots67(_expand_cands(d["glyph_ctx"], 16), 4, sm, enc, pred, mean, std, args.device)

                P_rt_tok, _ = _predict_slots67(d["frames"][:24], 6, sm, enc, pred, mean, std, args.device)
                P_nh_tok, _ = _predict_slots67(d["frames_nohint"][:24], 6, sm, enc, pred, mean, std, args.device)
                P_st_tok, _ = _predict_slots67(d["frames"][:4], 1, sm, enc, pred, mean, std, args.device)

                for m_name, P_x in (("routine", P_rt_tok), ("nohint", P_nh_tok), ("static", P_st_tok)):
                    es_chain = (P_x - P_g_tok).pow(2).mean(dim=(1, 2)).cpu().numpy()
                    if fs == "B" and m_name == "routine":
                        fontb_count_cache.setdefault((row["size_mode"], row["N"]), []).append(es_chain.astype(np.float64))
                    sc = _tie_scores(es_chain, row["N"], min_val=1)
                    sc["size_mode"] = row["size_mode"]
                    buckets["latent_chain"][m_name].append(sc)

                dir_scores = _score_candidates(
                    [("routine", d["frames_with_card"][:24], 6),
                     ("nohint", d["frames_nohint_with_card"][:24], 6),
                     ("static", d["frames_with_card"][:4], 1)],
                    _expand_cands(d["glyph_candidates"], 8), gm, enc, tgt, pred, mean, std, args.device,
                )
                s2_scores = _score_candidates(
                    [("routine", d["frames"][:24], 6), ("nohint", d["frames_nohint"][:24], 6), ("static", d["frames"][:4], 1)],
                    _expand_cands(d["sign_candidates"], 8), sm, enc, tgt, pred, mean, std, args.device,
                )
                for b_name, score_dict in (("direct_1hop", dir_scores), ("stage2_retain", s2_scores)):
                    for m_name in ("routine", "nohint", "static"):
                        sc = _tie_scores(score_dict[m_name]["tok"], row["N"], min_val=1)
                        sc["size_mode"] = row["size_mode"]
                        buckets[b_name][m_name].append(sc)

            wc_res[f"Font_{fs}"] = {
                b_name: {m_name: _summarize_ecount(rows, args.boot) for m_name, rows in m_dict.items()}
                for b_name, m_dict in buckets.items()
            }
        result["E_WrittenCount"] = wc_res

        # 3. E_WrittenGiveN (latent_chain_static_bayes, latent_chain_counted_given, direct_1hop)
        wg_res: dict[str, dict] = {}
        for fs in ("B", "A"):
            sub_items = [r for r in wg_items if r["font_split"] == fs]
            if not sub_items:
                continue
            rows_map: dict[str, list[dict]] = {
                "latent_chain_bayes_centered": [], "latent_chain_bayes_margin": [],
                "direct_1hop_transfer": [], "direct_1hop_transfer_tok": [],
                "direct_1hop_pure_request": [], "direct_1hop_bayes_centered": [], "direct_1hop_bayes_margin": [],
            }
            for row in sub_items:
                d = reader.load(row["file"])
                true_n = row["N"]
                opp_idxs = range(4, 8) if true_n <= 4 else range(0, 4)
                sm, gm, bm = d["sign_tokens"], d["glyph_tokens"], d["box_tokens"]
                box_cands = _expand_cands(d["box_candidates"], 8)
                glyph_cands = _expand_cands(d["glyph_candidates"], 8)

                # Continuous [8, 8] matrix: || P_sign(box_k) - P_sign(G_g) ||_2^2
                P_box_tok, _ = _predict_slots67(box_cands[:, :4], 1, sm, enc, pred, mean, std, args.device)
                P_g_tok, _ = _predict_slots67(_expand_cands(d["glyph_ctx"], 16), 4, sm, enc, pred, mean, std, args.device)
                M_chain = (P_box_tok.unsqueeze(1) - P_g_tok.unsqueeze(0)).pow(2).mean(dim=(2, 3)).cpu().numpy().astype(np.float64)
                c_cent, c_marg = bayes_given_energies(M_chain, true_n)
                rows_map["latent_chain_bayes_centered"].append(_record_egiven_row(c_cent, true_n, row["size_mode"], opp_idxs))
                rows_map["latent_chain_bayes_margin"].append(_record_egiven_row(c_marg, true_n, row["size_mode"], opp_idxs))

                # Direct 1-hop baselines on written plaque G_N
                d_sc = _score_candidates(
                    [("pure", d["frames_glyph"][:4], 1), ("xfer", d["frames_glyph"][:24], 6)],
                    box_cands, bm, enc, tgt, pred, mean, std, args.device,
                )
                rows_map["direct_1hop_pure_request"].append(_record_egiven_row(d_sc["pure"]["pool"], true_n, row["size_mode"], opp_idxs))
                rows_map["direct_1hop_transfer"].append(_record_egiven_row(d_sc["xfer"]["pool"], true_n, row["size_mode"], opp_idxs))
                rows_map["direct_1hop_transfer_tok"].append(_record_egiven_row(d_sc["xfer"]["tok"], true_n, row["size_mode"], opp_idxs))

                E_dir = _score_given_bayes(box_cands, glyph_cands, gm, enc, tgt, pred, mean, std, args.device)
                d_cent, d_marg = bayes_given_energies(E_dir, true_n)
                rows_map["direct_1hop_bayes_centered"].append(_record_egiven_row(d_cent, true_n, row["size_mode"], opp_idxs))
                rows_map["direct_1hop_bayes_margin"].append(_record_egiven_row(d_marg, true_n, row["size_mode"], opp_idxs))

            fs_out = {k: _summarize_egiven(v, args.boot) for k, v in rows_map.items()}
            if fs == "B":
                c_bc_rows, c_bm_rows = [], []
                for smode in ("area_matched", "size_opposed"):
                    counts_by_k = [fontb_count_cache.get((smode, k), []) for k in range(1, 9)]
                    n_oct = min((len(lst) for lst in counts_by_k), default=0)
                    for oct_i in range(n_oct):
                        # Within-scene token-aligned 8x8 matrix: row i is counted video N=i+1 vs its own 8 glyph cards.
                        M_cnt = np.stack([counts_by_k[k][oct_i] for k in range(8)], axis=0)
                        for q_idx in range(8):
                            true_n = q_idx + 1
                            opp_idxs = range(4, 8) if true_n <= 4 else range(0, 4)
                            c_cent, c_marg = bayes_given_energies(M_cnt, true_n)
                            c_bc_rows.append(_record_egiven_row(c_cent, true_n, smode, opp_idxs))
                            c_bm_rows.append(_record_egiven_row(c_marg, true_n, smode, opp_idxs))
                if c_bc_rows:
                    fs_out["latent_chain_counted_bayes_centered"] = _summarize_egiven(c_bc_rows, args.boot)
                    fs_out["latent_chain_counted_bayes_margin"] = _summarize_egiven(c_bm_rows, args.boot)
            wg_res[f"Font_{fs}"] = fs_out
        result["E_WrittenGiveN"] = wg_res

        # 4. E_GlyphList (Font B held-out)
        gl_buckets: dict[str, list[dict]] = {
            "latent_chain_list2glyph": [], "direct_1hop_glyph_list": [], "stage2_elist_retain": [],
        }
        for row in gl_items:
            d = reader.load(row["file"])
            sm, gm = d["sign_tokens"], d["glyph_tokens"]
            te = row["target_end"]
            P_l_tok, _ = _predict_slots67(d["frames_sign"][:24], 6, sm, enc, pred, mean, std, args.device)
            P_g_tok, _ = _predict_slots67(_expand_cands(d["glyph_ctx"], 16), 4, sm, enc, pred, mean, std, args.device)
            es_chain = (P_l_tok - P_g_tok).pow(2).mean(dim=(1, 2)).cpu().numpy()
            gl_buckets["latent_chain_list2glyph"].append(_tie_scores(es_chain, te, min_val=1))

            es_dir = _score_candidates(
                [("gl", d["frames_glyph"][:24], 6)], _expand_cands(d["glyph_candidates"], 8),
                gm, enc, tgt, pred, mean, std, args.device,
            )["gl"]["tok"]
            gl_buckets["direct_1hop_glyph_list"].append(_tie_scores(es_dir, te, min_val=1))

            es_s2 = _score_candidates(
                [("s2", d["frames_sign"][:24], 6)], _expand_cands(d["sign_candidates"], 8),
                sm, enc, tgt, pred, mean, std, args.device,
            )["s2"]["tok"]
            gl_buckets["stage2_elist_retain"].append(_tie_scores(es_s2, te, min_val=1))

        result["E_GlyphList"] = {
            m_name: {
                "overall": _summarize_group(rows, args.boot, seed=300),
                "S_2_6": _summarize_group([r for r in rows if r["true"] <= 6], args.boot, seed=301),
                "S_7_8": _summarize_group([r for r in rows if r["true"] >= 7], args.boot, seed=302),
            }
            for m_name, rows in gl_buckets.items()
        }
        result["elapsed_s"] = round(time.monotonic() - t0, 2)
        return result
    finally:
        reader.close()


def main():
    ap = argparse.ArgumentParser(prog="eval_stage3")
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

    res = evaluate_stage3(a)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)

    sa = res["shortcut_audit"]
    osub = sa["object_shortcuts"]
    ga, gb = sa["glyph_splits"]["Font_A"], sa["glyph_splits"]["Font_B"]
    print(f"[stage3-audit] fonts_disjoint={sa['fonts_disjoint']} "
          f"FontA(cv={ga['ink_cv']:.3f},corr={ga['abs_corr_ink_k']:.3f},l2tok={ga['mean_min_l2_tok']:.3f}) "
          f"FontB(cv={gb['ink_cv']:.3f},corr={gb['abs_corr_ink_k']:.3f},l2tok={gb['mean_min_l2_tok']:.3f}) "
          f"obj(ec={osub['ecount_area_size_opposed_acc']:.3f},eg={osub['egiven_area_size_opposed_acc']:.3f},"
          f"dur={osub['ecount_duration_corr_N']:.3f},inv={osub['egiven_size_opposed_strict_inversion_rate']:.3f}) "
          f"passed={sa['passed']}")
    if not a.audit_only:
        s2g_b = res["E_Sign2Glyph"]["Font_B"]["overall"]["exact"]
        g2s_b = res["E_Glyph2Sign"]["Font_B"]["overall"]["exact"]
        wc_b = res["E_WrittenCount"]["Font_B"]["latent_chain"]["routine"]["overall"]["exact"]
        wc_d = res["E_WrittenCount"]["Font_B"]["direct_1hop"]["routine"]["overall"]["exact"]
        wg_sb = res["E_WrittenGiveN"]["Font_B"]["latent_chain_bayes_centered"]["N_1_6"]["exact"]
        wg_cb = res["E_WrittenGiveN"]["Font_B"].get("latent_chain_counted_bayes_centered", {}).get("N_1_6", {}).get("exact", 0.0)
        gl_b = res["E_GlyphList"]["latent_chain_list2glyph"]["overall"]["exact"]
        print(f"[stage3-eval {res['name']} step={res['step']}] "
              f"S2G(B)={s2g_b:.3f} G2S(B)={g2s_b:.3f} | "
              f"WCount(B) chain={wc_b:.3f} dir={wc_d:.3f} | "
              f"WGiveN(B 1-6) static_chain={wg_sb:.3f} counted_chain={wg_cb:.3f} | "
              f"GList(B)={gl_b:.3f} in {res['elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()
