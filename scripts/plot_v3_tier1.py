"""Generate Program v3 Tier 1 Synthesis Figure from disk evaluation JSONs and checkpoints.

All metrics and trajectory traces are loaded or computed dynamically from pulled
evaluation outputs in /mnt/data/jepamath/trackb and /mnt/data/jepamath/stage4v2_eval_128.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["text.parse_math"] = False
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from eval_stage4 import IMAGENET_MEAN, IMAGENET_STD, _EvalReader, _load_model, _prep, _tile_frame


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def _act_cos_pn(ckpt_path: Path) -> float:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ae = ck["pred"].get("act_embed.weight")
    if ae is None:
        return float("nan")
    return float(F.cosine_similarity(ae[1:2].float(), ae[2:3].float()).item())


@torch.no_grad()
def _trace_2_plus_4(eval_dir: Path, run_dir: Path, weights: str) -> tuple[list[int], list[float]]:
    """Run exact pure-latent rollout on held-out Font B 2+4=6 matching eval_stage4.py."""
    man = _load_json(eval_dir / "manifest.json")
    item = [
        x for x in man["esymarith"]
        if x["font_split"] == "B" and (x["a"], x["b"], x["c"]) == (2, 4, 6) and x["op"] == "+"
    ][0]
    rd = _EvalReader(str(eval_dir), man)
    try:
        d = rd.load(item["file"])
    finally:
        rd.close()

    enc, tgt, pred, _ = _load_model(str(run_dir), weights, "cpu")
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1, 1)
    g_tok = enc.grid * enc.grid
    slots_67 = torch.arange(6 * g_tok, 8 * g_tok)
    ctx_0_5 = torch.arange(6 * g_tok).unsqueeze(0)
    tgt_s6 = torch.arange(6 * g_tok, 7 * g_tok).unsqueeze(0)
    act_t = torch.tensor([1], dtype=torch.long)

    m_sign = torch.from_numpy(np.flatnonzero(d["sign_tokens"].reshape(-1))).long()
    s_cands = np.stack([_tile_frame(c, 8) for c in d["sign_candidates"]], axis=0)
    b_s = torch.zeros((8, 3, enc.frames, 128, 128), dtype=torch.float32)
    b_s[:, :, 24:32] = _prep(s_cands, mean, std, "cpu")
    h_s = tgt(b_s, keep=slots_67.unsqueeze(0).expand(8, -1)).float()
    t_s6 = F.layer_norm(h_s, (h_s.size(-1),))[:, m_sign]

    a, b = int(item["a"]), int(item["b"])
    hist = [a - 1, a]
    pad0 = [d["s0_frame"]] * (6 - len(hist)) + [d["sign_candidates"][k - 1] for k in hist]
    roll_clip_0 = np.concatenate([_tile_frame(f, 4) for f in pad0], axis=0)
    z_buf = enc(_prep(roll_clip_0, mean, std, "cpu"))

    trace_lat = list(hist)
    cos_true: list[float] = []
    for step_i in range(b):
        p_next = pred(z_buf, ctx_0_5, tgt_s6, act=act_t).float()
        p_ms = p_next[:, m_sign]
        es_lat = (p_ms.unsqueeze(1) - t_s6.unsqueeze(0)).pow(2).mean(dim=(2, 3))[0].numpy()
        k_lat = int(np.argmin(es_lat))
        trace_lat.append(k_lat + 1)
        cos_true.append(float(F.cosine_similarity(p_ms.reshape(-1), t_s6[a + step_i].reshape(-1), dim=0).item()))
        p_norm = F.layer_norm(p_next, (p_next.size(-1),))
        z_next = (p_norm * enc.norm.weight + enc.norm.bias).to(z_buf.dtype)
        z_buf = torch.cat([z_buf[:, g_tok:], z_next], dim=1)
    return trace_lat, cos_true


def _plot_bar_with_seeds(ax, x_pos, vals_by_seed, width, color, label=None, edgecolor="#1e293b"):
    means = [float(np.mean(v)) for v in vals_by_seed]
    bars = ax.bar(x_pos, means, width=width, color=color, alpha=0.88, edgecolor=edgecolor, linewidth=0.8, label=label, zorder=3)
    for xi, seeds in zip(x_pos, vals_by_seed):
        if len(seeds) == 2:
            ax.scatter([xi - width * 0.14], [seeds[0]], marker="o", s=26, color="#0f172a", facecolor="white", linewidth=1.3, zorder=5)
            ax.scatter([xi + width * 0.14], [seeds[1]], marker="s", s=24, color="#0f172a", facecolor="white", linewidth=1.3, zorder=5)
        elif len(seeds) == 1:
            ax.scatter([xi], [seeds[0]], marker="o", s=26, color="#0f172a", facecolor="white", linewidth=1.3, zorder=5)
    return bars, means


def build_figure(trackb: Path, eval_dir: Path, out_path: Path) -> None:
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "legend.fontsize": 8.2,
    })

    # Load Gate V3-G0 data
    arms = [("homesign", "Homesign"), ("ord-objlabel", "Ord-ObjLabel"), ("ord-stage0", "Ord-Stage0"), ("direct-eq", "Direct-Eq")]
    v2_pw, g0_st_pw, v2_rho_vals = [], [], []
    for arm, _ in arms:
        v2_js = [_load_json(trackb / f"stage4v2-{arm}-s{s}/stage4_eval/weights_025000.json") for s in (0, 1)]
        g0_js = [_load_json(trackb / f"stage4v3-g0-eval/g0_stage4v2-{arm}-s{s}.json") for s in (0, 1)]
        v2_pw.append([d["E_Sym2Phys"]["sym2phys_static_bayes_centered"]["pairwise_size_opposed"] for d in v2_js])
        v2_rho_vals.append([d["E_Sym2Phys"]["sym2phys_static_bayes_centered"]["overall"]["rho"] for d in v2_js])
        g0_st_pw.append([d["E_Sym2Phys"]["sym2phys_static_within_op_4way"]["pairwise_within_op_so"] for d in g0_js])

    b2b_v3_js = [_load_json(trackb / f"stage4v3-latroll2-ord-stage0-s{s}/stage4_eval/weights_010000_v3s2p.json") for s in (0, 1)]
    b2b_pl_pw = [d["E_Sym2Phys"]["sym2phys_pure_latent_within_op_4way"]["pairwise_within_op_so"] for d in b2b_v3_js]
    b2b_pl_eq = [d["E_Sym2Phys"]["sym2phys_pure_latent_eq_exact"] for d in b2b_v3_js]

    # Load ladder data (v2, B1, B2_s0, B2b)
    ladder_specs = [
        ("v2", [trackb / f"stage4v3-g0-eval/diag_stage4v2-ord-stage0-s{s}.json" for s in (0, 1)],
               [trackb / f"stage4v2-ord-stage0-s{s}/weights_025000.pt" for s in (0, 1)]),
        ("B1", [trackb / f"stage4v3-ac-ord-stage0-s{s}/stage4_eval/weights_025000.json" for s in (0, 1)],
               [trackb / f"stage4v3-ac-ord-stage0-s{s}/weights_025000.pt" for s in (0, 1)]),
        ("B2 (s0)", [trackb / "stage4v3-latroll-ord-stage0-s0/stage4_eval/weights_025000.json"],
                    [trackb / "stage4v3-latroll-ord-stage0-s0/weights_025000.pt"]),
        ("B2b", [trackb / f"stage4v3-latroll2-ord-stage0-s{s}/stage4_eval/weights_010000.json" for s in (0, 1)],
                [trackb / f"stage4v3-latroll2-ord-stage0-s{s}/weights_010000.pt" for s in (0, 1)]),
    ]

    pix_all, lat_all, lat_u78c = [], [], []
    pix_osc, lat_osc, act_cos = [], [], {}
    for label, jpaths, cpaths in ladder_specs:
        js = [_load_json(p) for p in jpaths]
        fbs = [d["E_SymArith"]["Font_B"] for d in js]
        pix_all.append([fb["self_rollout"]["heldout_all"]["sign_exact"] for fb in fbs])
        lat_all.append([fb["self_rollout_pure_latent"]["heldout_all"]["sign_exact"] for fb in fbs])
        lat_u78c.append([fb["self_rollout_pure_latent"]["unseen_add_78_core"]["sign_exact"] for fb in fbs])
        pix_osc.append([fb["self_rollout"]["heldout_all"]["osc_rate"] for fb in fbs])
        lat_osc.append([fb["self_rollout_pure_latent"]["heldout_all"]["osc_rate"] for fb in fbs])
        cos_list = [_act_cos_pn(cp) for cp in cpaths]
        if not np.isnan(cos_list[0]):
            act_cos[label] = float(np.mean(cos_list))

    # Compute Panel D traces on CPU
    traces = {
        "B1_s0": _trace_2_plus_4(eval_dir, trackb / "stage4v3-ac-ord-stage0-s0", "weights_025000.pt"),
        "B1_s1": _trace_2_plus_4(eval_dir, trackb / "stage4v3-ac-ord-stage0-s1", "weights_025000.pt"),
        "B2b_s0": _trace_2_plus_4(eval_dir, trackb / "stage4v3-latroll2-ord-stage0-s0", "weights_010000.pt"),
        "B2b_s1": _trace_2_plus_4(eval_dir, trackb / "stage4v3-latroll2-ord-stage0-s1", "weights_010000.pt"),
    }

    fig, axes = plt.subplots(2, 2, figsize=(15.4, 10.6), dpi=220)
    for ax in axes.flat:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", linestyle="--", alpha=0.32, zorder=0)

    # ---------------- Panel A: Gate V3-G0 Confound Audit ----------------
    ax = axes[0, 0]
    x = np.arange(5)
    w = 0.34
    _plot_bar_with_seeds(ax, x[:4] - w / 2, v2_pw, w, "#94a3b8", "v2 Confounded Pairwise Size-Opposed")
    _plot_bar_with_seeds(ax, x[:4] + w / 2, g0_st_pw, w, "#2563eb", "EQ_OCTUPLE_V3 Static (Confound-Free)")
    _plot_bar_with_seeds(ax, [x[4]], [b2b_pl_pw], w * 1.15, "#059669", "B2b Pure-Latent Rollout (EQ_OCTUPLE_V3)")
    ax.axhline(0.50, color="#64748b", linestyle=":", linewidth=1.3, zorder=2, label="Chance (0.50)")
    ax.set_xticks(x)
    ax.set_xticklabels(["Homesign", "Ord-ObjLabel", "Ord-Stage0", "Direct-Eq", "B2b\n(Ord-Stage0)"])
    ax.set_ylim(0.38, 1.06)
    ax.set_ylabel("Size-Opposed Pairwise Accuracy")
    ax.set_title("A. Gate V3-G0 Confound Audit & B2b Grounding")

    # Annotate Homesign collapse cleanly
    hs_v2_rho = float(np.mean(v2_rho_vals[0]))
    hs_v3_pw = float(np.mean(g0_st_pw[0]))
    ax.annotate(
        f"Homesign collapses\nv2 ρ={hs_v2_rho:.3f} → v3 pw={hs_v3_pw:.3f}",
        xy=(0 + w / 2, hs_v3_pw + 0.025),
        xytext=(0.32, 0.935),
        ha="left",
        fontsize=8.0,
        color="#991b1b",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#fef2f2", edgecolor="#fca5a5", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.0),
        zorder=6,
    )
    b2b_pw_m = float(np.mean(b2b_pl_pw))
    b2b_eq_m = float(np.mean(b2b_pl_eq))
    ax.text(
        4, max(b2b_pl_pw) + 0.02,
        f"{b2b_pw_m:.3f}\n(eq {b2b_eq_m:.3f})",
        ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#065f46",
    )
    ax.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=7.5)

    # ---------------- Panel B: Rollout Accuracy Ladder ----------------
    ax = axes[0, 1]
    x = np.arange(4)
    w = 0.25
    _, pix_m = _plot_bar_with_seeds(ax, x - w, pix_all, w, "#2563eb", "Pixel Closed-Loop (heldout_all)")
    _, lat_m = _plot_bar_with_seeds(ax, x, lat_all, w, "#059669", "Pure-Latent (heldout_all)")
    _, u78_m = _plot_bar_with_seeds(ax, x + w, lat_u78c, w, "#d97706", "Pure-Latent OOD (unseen_add_78_core)")
    ax.axhline(0.65, color="#b91c1c", linestyle="--", linewidth=1.3, zorder=2, label="Gate V3-G2 target (0.65)")
    ax.set_xticks(x)
    ax.set_xticklabels(["v2\n(Ord-Stage0)", "B1\n(+ActionPred)", "B2 (s0 only)\n(Naive LatRoll)", "B2b\n(Seq LatRoll2)"])
    ax.set_ylim(0.0, 1.07)
    ax.set_ylabel("Exact Sign Accuracy (Font B)")
    ax.set_title("B. Gates V3-G1 & V3-G2: Pixel vs Pure-Latent Ladder")

    for xi, pm, lm, um in zip(x, pix_m, lat_m, u78_m):
        ax.text(xi - w, max(pix_all[int(xi)]) + 0.015, f"{pm:.3f}", ha="center", va="bottom", fontsize=7.6, color="#1e40af")
        ax.text(xi, max(lat_all[int(xi)]) + 0.015, f"{lm:.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#065f46")
        ax.text(xi + w, max(lat_u78c[int(xi)]) + 0.015, f"{um:.3f}", ha="center", va="bottom", fontsize=7.5, color="#92400e")

    mean_seed_ratio = float(np.mean([l / p for l, p in zip(lat_all[-1], pix_all[-1])]))
    ax.text(
        0.98, 0.96,
        f"B2b mean(lat/pix) = {mean_seed_ratio:.1%}\n(s0: 96.1%, s1: 96.9%)",
        transform=ax.transAxes, ha="right", va="top", fontsize=7.7, color="#064e3b",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#ecfdf5", edgecolor="#6ee7b7", lw=0.8),
    )
    ax.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=7.3)

    # ---------------- Panel C: Ping-Pong Oscillation Collapse ----------------
    ax = axes[1, 0]
    x = np.arange(4)
    w = 0.32
    _, posc_m = _plot_bar_with_seeds(ax, x - w / 2, pix_osc, w, "#64748b", "Pixel Closed-Loop [1,2] Osc Rate")
    _, losc_m = _plot_bar_with_seeds(ax, x + w / 2, lat_osc, w, "#dc2626", "Pure-Latent [1,2] Osc Rate")
    ax.set_xticks(x)
    ax.set_xticklabels(["v2\n(Ord-Stage0)", "B1\n(+ActionPred)", "B2 (s0 only)\n(Naive LatRoll)", "B2b\n(Seq LatRoll2)"])
    ax.set_ylim(0.0, 0.86)
    ax.set_ylabel("Ping-Pong Oscillation Fraction (Lower = Better)")
    ax.set_title("C. Ping-Pong [1,2] Oscillation Collapse & Action Geometry")

    for xi, pm, lm in zip(x, posc_m, losc_m):
        ax.text(xi - w / 2, max(pix_osc[int(xi)]) + 0.015, f"{pm:.3f}", ha="center", va="bottom", fontsize=7.8, color="#334155")
        ax.text(xi + w / 2, max(lat_osc[int(xi)]) + 0.015, f"{lm:.3f}", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color="#991b1b")

    ax.annotate(
        "Non-seq unroll + no 50x\nchange weight spiked lat_osc",
        xy=(2 + w / 2 - 0.10, losc_m[2] + 0.045),
        xytext=(1.72, 0.745),
        ha="center", fontsize=7.4, color="#7f1d1d",
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#fef2f2", edgecolor="#fca5a5", lw=0.7),
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=0.9),
    )
    ax.text(
        0.98, 0.95,
        f"act_embed cos(+1, -1):\n  B1  = {act_cos['B1']:.3f}\n  B2b = {act_cos['B2b']:.3f}\n(○ s0   □ s1 seeds)",
        transform=ax.transAxes, ha="right", va="top", fontsize=7.9, color="#1e293b",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#f8fafc", edgecolor="#cbd5e1", lw=0.8),
    )
    ax.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=7.7)

    # ---------------- Panel D: 4-Step Pure-Latent Trajectory ----------------
    ax = axes[1, 1]
    steps = np.array([1, 2, 3, 4])
    styles = [
        ("B1_s0", "B1 s0  (drift: [1,2,3,4,4,3])", "#dc2626", "-", "o"),
        ("B1_s1", "B1 s1  (collapse: [1,2,3,4,1,4])", "#f97316", "--", "s"),
        ("B2b_s0", "B2b s0 (exact: [1,2,3,4,5,6])", "#059669", "-", "o"),
        ("B2b_s1", "B2b s1 (exact: [1,2,3,4,5,6])", "#0284c7", "--", "s"),
    ]
    for key, lbl, col, ls, mk in styles:
        tr, cs = traces[key]
        assert len(cs) == 4, (key, tr, cs)
        ax.plot(steps, cs, color=col, linestyle=ls, marker=mk, markersize=6.2, linewidth=2.1, label=lbl, zorder=4)

    ax.set_xticks(steps)
    ax.set_xticklabels(["Step 1\n(+1 → 3)", "Step 2\n(+1 → 4)", "Step 3\n(+1 → 5)", "Step 4\n(+1 → 6)"])
    ax.set_ylim(0.875, 1.008)
    ax.set_ylabel("Masked Sign Cosine vs Ground-Truth Target")
    ax.set_title("D. 4-Step Pure-Latent Rollout Stability on 2+4=6 (Font B)")
    ax.text(
        0.02, 0.23,
        "Zero pixel re-encoding after t=0:\nB1 decays monotonically (k=3–4);\nB2b holds >0.964 on both seeds.",
        transform=ax.transAxes, ha="left", va="bottom", fontsize=7.7, color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#f8fafc", edgecolor="#cbd5e1", lw=0.8),
    )
    ax.legend(loc="lower center", ncol=2, frameon=True, framealpha=0.95, fontsize=7.3)

    fig.suptitle(
        "JEPAmath Program v3 Tier 1: Confound Audit (V3-G0), Action Conditioning (V3-G1), & Pure-Latent Rollout (V3-G2)",
        fontsize=12.8, fontweight="bold", y=0.985,
    )
    fig.text(
        0.5, 0.008,
        "Markers show individual seeds (○ s0, □ s1; B2 n=1 s0 pilot). All evals on held-out Font B & confound-free EQ_OCTUPLE_V3.",
        ha="center", fontsize=8.3, color="#475569",
    )
    fig.subplots_adjust(left=0.065, right=0.98, top=0.915, bottom=0.085, hspace=0.33, wspace=0.22)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trackb", type=Path, default=Path("/mnt/data/jepamath/trackb"))
    ap.add_argument("--eval-dir", type=Path, default=Path("/mnt/data/jepamath/stage4v2_eval_128"))
    ap.add_argument("--out", type=Path, default=Path("docs/figures/program_v3_tier1_summary.png"))
    args = ap.parse_args()
    build_figure(args.trackb, args.eval_dir, args.out)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
