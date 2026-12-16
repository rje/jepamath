"""Stage 5 evaluation suite: Zero-loop, zero-pixel-snap Dual-Register Internal Self-Halting.

Reads packed `stage5_dualreg_eval_128.tar` and runs blind fixed-horizon T_max = 8 pure
continuous latent rollouts (zero encoder calls after t=0, zero Python `for` loop on `b_hat`).
Reports:
  1. autonomous_energy_halt : starts from decoded Font B (a_hat, b_hat, op_hat)
  2. oracle_init_energy_halt: starts from init_true_frame + true_op (isolates dynamics/halting)
  3. linear_halt_head       : frozen LogisticRegression fit on trained_{add,sub} rem tokens -> zero-shot OOD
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from eval_stage2 import _load_model, _prep, _score_candidates, _stratified_boot_ci, _stratified_subset  # noqa: E402
from eval_stage3 import _EvalReader, _expand_cands  # noqa: E402
from eval_stage4 import _has_pingpong, _safe_spearman, _tile_frame  # noqa: E402
from jepagen.glyph_fonts import FONT_B_FILES  # noqa: E402
from jepagen.stage4 import UNSEEN_ADD_78_CORE  # noqa: E402
from jepaeval.vjepa import IMAGENET_MEAN, IMAGENET_STD  # noqa: E402

T_MAX = 8
UNSEEN_CORE_SET = set(UNSEEN_ADD_78_CORE)


def compose_dualreg(
    s0_frame: np.ndarray,
    sign_cands_dual: np.ndarray,
    rem_cands_dual: np.ndarray,
    acc_id: int,
    rem_id: int,
    split_col: int = 64,
) -> np.ndarray:
    """Compose dual-register [H, W, 3] frame cleanly from left acc candidate & right rem candidate."""
    _ = s0_frame  # preserved for signature symmetry / fallback reference
    out = sign_cands_dual[int(acc_id)].copy()
    out[:, split_col:] = rem_cands_dual[int(rem_id), :, split_col:]
    return out


def _mask_split_col(sm: np.ndarray, rm: np.ndarray, patch: int = 8, width: int = 128) -> int:
    """Return pixel column halfway between left and right plaque masks (defaults to width // 2)."""
    s_cols = np.where(sm.any(axis=0))[0]
    r_cols = np.where(rm.any(axis=0))[0]
    if len(s_cols) == 0 or len(r_cols) == 0:
        return width // 2
    s_right = (int(s_cols.max()) + 1) * patch
    r_left = int(r_cols.min()) * patch
    if s_right <= r_left:
        return (s_right + r_left) // 2
    return width // 2


@torch.no_grad()
def _encode_mask_targets(
    cands_dual: np.ndarray,
    mask: np.ndarray,
    enc,
    tgt,
    mean: torch.Tensor,
    std: torch.Tensor,
    device: str,
) -> torch.Tensor:
    """Encode N dual-plaque candidates [N, H, W, 3] into layer-normed slot-6 tokens [N, M_sp, D]."""
    G = enc.grid * enc.grid
    slots_67 = torch.arange(6 * G, 8 * G, device=device)
    m_idx = torch.from_numpy(np.flatnonzero(mask.reshape(-1))).to(device=device, dtype=torch.long)
    cands_8 = _expand_cands(cands_dual, 8)
    n_c = cands_8.shape[0]
    b = torch.zeros((n_c, 3, enc.frames, 128, 128), device=device, dtype=torch.float32)
    b[:, :, 24:32] = _prep(cands_8, mean, std, device)
    h = tgt(b, keep=slots_67.unsqueeze(0).expand(n_c, -1)).float()
    return F.layer_norm(h, (h.size(-1),))[:, m_idx]


@torch.no_grad()
def _run_blind_rollout(
    init_frame: np.ndarray,
    init_acc: int,
    b_init: int,
    op_act: int,
    s0_dual_frame: np.ndarray,
    t_acc: torch.Tensor,
    t_rem: torch.Tensor,
    m_sign: torch.Tensor,
    m_rem: torch.Tensor,
    enc,
    pred,
    mean: torch.Tensor,
    std: torch.Tensor,
    device: str,
    t_max: int = T_MAX,
) -> dict:
    """Execute blind fixed-horizon T_max pure continuous latent rollout (zero pixel snap-back)."""
    G = enc.grid * enc.grid
    ctx_0_5 = torch.arange(6 * G, device=device).unsqueeze(0)
    tgt_s6 = torch.arange(6 * G, 7 * G, device=device).unsqueeze(0)
    act_t = torch.tensor([int(op_act)], device=device, dtype=torch.long)

    pad0 = [s0_dual_frame] * 5 + [init_frame]
    roll_clip_0 = np.concatenate([_tile_frame(f, 4) for f in pad0], axis=0)
    z_buf = enc(_prep(roll_clip_0, mean, std, device))

    acc_trace: list[int] = []
    rem_trace: list[int] = []
    cos_list: list[float] = []
    rem_feats: list[np.ndarray] = []

    t_acc_18 = t_acc[1:]  # S_1..S_8
    for _ in range(t_max):
        p_next = pred(z_buf, ctx_0_5, tgt_s6, act=act_t).float()
        p_acc = p_next[:, m_sign]
        p_rem = p_next[:, m_rem]

        es_acc = (p_acc.unsqueeze(1) - t_acc_18.unsqueeze(0)).pow(2).mean(dim=(2, 3))[0].cpu().numpy()
        es_rem = (p_rem.unsqueeze(1) - t_rem.unsqueeze(0)).pow(2).mean(dim=(2, 3))[0].cpu().numpy()
        acc_t = int(np.argmin(es_acc)) + 1
        rem_t = int(np.argmin(es_rem))

        cos_a = float(F.cosine_similarity(p_acc.reshape(-1), t_acc_18[acc_t - 1].reshape(-1), dim=0).item())
        cos_r = float(F.cosine_similarity(p_rem.reshape(-1), t_rem[rem_t].reshape(-1), dim=0).item())
        cos_list.append(0.5 * (cos_a + cos_r))
        acc_trace.append(acc_t)
        rem_trace.append(rem_t)
        rem_feats.append(p_rem.mean(dim=1)[0].cpu().numpy())

        p_norm = F.layer_norm(p_next, (p_next.size(-1),))
        z_next = (p_norm * enc.norm.weight + enc.norm.bias).to(z_buf.dtype)
        z_buf = torch.cat([z_buf[:, G:], z_next], dim=1)

    if b_init == 0:
        t_halt = 0
        halt_detected = 1.0
        acc_at_halt = int(init_acc)
        cos_final = cos_list[-1]
        stable = 1.0 if all(acc_trace[j] == acc_at_halt and rem_trace[j] == 0 for j in range(t_max)) else 0.0
    else:
        zero_idxs = [i for i, r in enumerate(rem_trace) if r == 0]
        if zero_idxs:
            h_idx = zero_idxs[0]
            t_halt = h_idx + 1
            halt_detected = 1.0
            acc_at_halt = int(acc_trace[h_idx])
            cos_final = cos_list[h_idx]
            stable = 1.0 if all(acc_trace[j] == acc_at_halt and rem_trace[j] == 0 for j in range(h_idx, t_max)) else 0.0
        else:
            t_halt = t_max
            halt_detected = 0.0
            acc_at_halt = int(acc_trace[-1])
            cos_final = cos_list[-1]
            stable = 0.0

    osc_seq = [init_acc, *acc_trace]
    return {
        "acc_trace": acc_trace,
        "rem_trace": rem_trace,
        "rem_feats": np.stack(rem_feats, axis=0),
        "t_halt": int(t_halt),
        "halt_detected": float(halt_detected),
        "acc_at_halt": int(acc_at_halt),
        "fixed_T8_acc": int(acc_trace[-1]),
        "fixed_T8_rem": int(rem_trace[-1]),
        "post_halt_stable": float(stable),
        "osc": float(_has_pingpong(osc_seq)),
        "cos_final": float(cos_final),
    }


def _summarize_rows(rows: list[dict], boot: int, seed: int) -> dict:
    if not rows:
        return {"n": 0, "halt_sign_exact": 0.0, "halt_step_acc": 0.0}
    trues_c = np.asarray([r["c"] for r in rows], dtype=float)
    preds_c = np.asarray([r["acc_at_halt"] for r in rows], dtype=float)
    out = {
        "n": len(rows),
        "halt_sign_exact": float(np.mean([r["halt_sign_exact"] for r in rows])),
        "halt_step_acc": float(np.mean([r["halt_step_acc"] for r in rows])),
        "halt_detected_rate": float(np.mean([r["halt_detected"] for r in rows])),
        "fixed_T8_exact": float(np.mean([r["fixed_T8_exact"] for r in rows])),
        "fixed_T8_rem0": float(np.mean([r["fixed_T8_rem0"] for r in rows])),
        "post_halt_stable": float(np.mean([r["post_halt_stable"] for r in rows])),
        "osc_rate": float(np.mean([r["osc"] for r in rows])),
        "mean_cos_final": float(np.mean([r["cos_final"] for r in rows])),
        "mae": float(np.mean(np.abs(preds_c - trues_c))),
        "rho": _safe_spearman(trues_c, preds_c),
        "a_dec_acc": float(np.mean([r["a_dec_acc"] for r in rows])),
        "b_dec_acc": float(np.mean([r["b_dec_acc"] for r in rows])),
        "op_dec_acc": float(np.mean([r["op_dec_acc"] for r in rows])),
    }
    if boot > 0:
        strata = [(r["c"], r["group"]) for r in rows]
        out["halt_sign_exact_ci"] = _stratified_boot_ci(
            rows, strata, lambda xs: np.mean([x["halt_sign_exact"] for x in xs]), boot, seed,
        )
        out["halt_step_acc_ci"] = _stratified_boot_ci(
            rows, strata, lambda xs: np.mean([x["halt_step_acc"] for x in xs]), boot, seed + 1,
        )
    return out


def _group_specs() -> list[tuple[str, object]]:
    return [
        ("trained_add", lambda r: r["group"] == "trained_add"),
        ("trained_sub", lambda r: r["group"] == "trained_sub"),
        ("trained_all", lambda r: r["group"] in ("trained_add", "trained_sub")),
        ("heldout_add", lambda r: r["group"] == "heldout_add"),
        ("heldout_sub", lambda r: r["group"] == "heldout_sub"),
        ("heldout_all", lambda r: r["group"] in ("heldout_add", "heldout_sub")),
        ("unseen_add_78_core", lambda r: r["group"] == "unseen_add_78_core"),
        ("unseen_sub_78", lambda r: r["group"] == "unseen_sub_78"),
        ("already_halted", lambda r: r["group"] == "already_halted"),
    ]


def evaluate_stage5_dualreg(args) -> dict:
    with open(os.path.join(args.eval_dir, "manifest.json")) as f:
        man = json.load(f)
    items = _stratified_subset(man.get("items", []), args.limit, lambda r: (r["group"], r["c"]))
    font_ok = all(os.path.basename(r["font_file"]) in FONT_B_FILES for r in items)

    enc, tgt, pred, step = _load_model(args.run, args.weights, args.device)
    mean = torch.tensor(IMAGENET_MEAN, device=args.device, dtype=torch.float32).view(1, 3, 1, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=args.device, dtype=torch.float32).view(1, 3, 1, 1, 1)

    reader = _EvalReader(args.eval_dir, man)
    auto_rows: list[dict] = []
    oracle_rows: list[dict] = []
    try:
        for row in items:
            d = reader.load(row["file"])
            true_op = row["op"]
            true_a, true_b, true_c = int(row["a"]), int(row["b"]), int(row["c"])
            sm, rm = d["sign_tokens"], d["rem_tokens"]
            m_sign = torch.from_numpy(np.flatnonzero(sm.reshape(-1))).to(device=args.device, dtype=torch.long)
            m_rem = torch.from_numpy(np.flatnonzero(rm.reshape(-1))).to(device=args.device, dtype=torch.long)

            s_plain_1_8 = _expand_cands(d["sign_candidates_plain"], 8)
            s_plain_0_8 = (
                _expand_cands(np.concatenate([d["s0_plain_frame"][None], d["sign_candidates_plain"]], axis=0), 8)
                if "s0_plain_frame" in d else s_plain_1_8
            )
            a_clip = _tile_frame(d["eq_pure_frames"][0], 16)
            b_clip = _tile_frame(d["eq_pure_frames"][8], 16)
            es_a = _score_candidates([("a", a_clip, 4)], s_plain_1_8, sm, enc, tgt, pred, mean, std, args.device, act=0)["a"]["tok"]
            es_b = _score_candidates([("b", b_clip, 4)], s_plain_0_8, sm, enc, tgt, pred, mean, std, args.device, act=0)["b"]["tok"]
            a_hat = int(np.argmin(es_a)) + 1
            b_hat = int(np.argmin(es_b)) if len(es_b) == 9 else int(np.argmin(es_b)) + 1

            es_op_s = _score_candidates([("op", d["op_probe_frames"], 6)], s_plain_1_8, sm, enc, tgt, pred, mean, std, args.device, act=0)["op"]["tok"]
            op_hat = "+" if float(es_op_s[2]) < float(es_op_s[0]) else "-"

            t_acc = _encode_mask_targets(d["sign_candidates_dual"], sm, enc, tgt, mean, std, args.device)
            t_rem = _encode_mask_targets(d["rem_candidates_dual"], rm, enc, tgt, mean, std, args.device)

            split_col = _mask_split_col(sm, rm, patch=enc.patch, width=128)
            init_auto = compose_dualreg(
                d["s0_dual_frame"], d["sign_candidates_dual"], d["rem_candidates_dual"], a_hat, b_hat, split_col=split_col,
            )
            act_auto = 1 if op_hat == "+" else 2
            act_true = 1 if true_op == "+" else 2

            roll_a = _run_blind_rollout(
                init_auto, a_hat, b_hat, act_auto, d["s0_dual_frame"],
                t_acc, t_rem, m_sign, m_rem, enc, pred, mean, std, args.device,
            )
            roll_o = _run_blind_rollout(
                d["init_true_frame"], true_a, true_b, act_true, d["s0_dual_frame"],
                t_acc, t_rem, m_sign, m_rem, enc, pred, mean, std, args.device,
            )
            dec_meta = {
                "group": row["group"], "op": true_op, "a": true_a, "b": true_b, "c": true_c,
                "a_dec_acc": float(a_hat == true_a),
                "b_dec_acc": float(b_hat == true_b),
                "op_dec_acc": float(op_hat == true_op),
            }
            for bucket, rr in ((auto_rows, roll_a), (oracle_rows, roll_o)):
                bucket.append({
                    **dec_meta,
                    **rr,
                    "halt_sign_exact": float(rr["acc_at_halt"] == true_c),
                    "halt_step_acc": float(rr["t_halt"] == true_b),
                    "fixed_T8_exact": float(rr["fixed_T8_acc"] == true_c),
                    "fixed_T8_rem0": float(rr["fixed_T8_rem"] == 0),
                })
    finally:
        reader.close()

    # Fit linear_halt_head strictly on trained_add + trained_sub autonomous rollouts
    train_subset = [r for r in auto_rows if r["group"] in ("trained_add", "trained_sub")]
    linear_out: dict = {}
    if train_subset:
        x_tr = np.concatenate([r["rem_feats"] for r in train_subset], axis=0)
        y_tr = np.concatenate([np.array([1 if (s + 1) >= r["b"] else 0 for s in range(T_MAX)]) for r in train_subset], axis=0)
        if len(np.unique(y_tr)) >= 2:
            clf = LogisticRegression(max_iter=1000, C=1.0).fit(x_tr, y_tr)
            for gname, pfn in _group_specs():
                sub = [r for r in auto_rows if pfn(r)]
                if not sub:
                    continue
                x_g = np.concatenate([r["rem_feats"] for r in sub], axis=0)
                y_g = np.concatenate([np.array([1 if (s + 1) >= r["b"] else 0 for s in range(T_MAX)]) for r in sub], axis=0)
                probs = clf.predict_proba(x_g)[:, 1].reshape(len(sub), T_MAX)
                auroc = float(roc_auc_score(y_g, probs.reshape(-1))) if len(np.unique(y_g)) >= 2 else float("nan")
                step_accs, sign_exacts = [], []
                for idx, r in enumerate(sub):
                    hits = np.where(probs[idx] >= 0.5)[0]
                    t_lin = int(hits[0] + 1) if len(hits) > 0 else T_MAX
                    step_accs.append(float(t_lin == r["b"]))
                    sign_exacts.append(float(r["acc_trace"][t_lin - 1] == r["c"]))
                linear_out[gname] = {
                    "n": len(sub),
                    "auroc": auroc,
                    "halt_step_acc": float(np.mean(step_accs)),
                    "halt_sign_exact": float(np.mean(sign_exacts)),
                }

    # Drop large numpy feature arrays before serializing summary JSON
    gspecs = _group_specs()
    out_summary = {
        "name": args.name or os.path.basename(args.run.rstrip("/")),
        "run": args.run,
        "weights": args.weights,
        "step": int(step),
        "eval_dir": args.eval_dir,
        "n_items": len(items),
        "fonts_all_B": bool(font_ok),
        "autonomous_energy_halt": {
            gname: _summarize_rows([r for r in auto_rows if pfn(r)], args.boot, seed=400 + gi)
            for gi, (gname, pfn) in enumerate(gspecs)
        },
        "oracle_init_energy_halt": {
            gname: _summarize_rows([r for r in oracle_rows if pfn(r)], args.boot, seed=500 + gi)
            for gi, (gname, pfn) in enumerate(gspecs)
        },
        "linear_halt_head": linear_out,
    }
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(out_summary, f, indent=1)
    return out_summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--weights", default="weights_012000.pt")
    ap.add_argument("--name", default="")
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    t0 = time.monotonic()
    res = evaluate_stage5_dualreg(args)
    print(f"[eval_stage5_dualreg] {res['name']} step={res['step']} n={res['n_items']} in {time.monotonic() - t0:.1f}s", flush=True)
    for mode in ("autonomous_energy_halt", "oracle_init_energy_halt"):
        print(f"--- {mode} ---")
        for g in ("trained_all", "heldout_all", "unseen_add_78_core", "unseen_sub_78", "already_halted"):
            m = res[mode].get(g, {})
            if m.get("n", 0) > 0:
                print(
                    f"  {g:20s} n={m['n']:3d} halt_ex={m['halt_sign_exact']:.3f} "
                    f"t_halt_acc={m['halt_step_acc']:.3f} det={m['halt_detected_rate']:.3f} "
                    f"T8_ex={m['fixed_T8_exact']:.3f} rem0={m['fixed_T8_rem0']:.3f} stable={m['post_halt_stable']:.3f}"
                )


if __name__ == "__main__":
    main()
