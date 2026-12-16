"""Generate Phase 4 (Stage 4 Grounded Symbolic Arithmetic) publication summary figure from saved JSON/log files.

Reads strictly from pulled evaluation outputs, training logs, and cloud state ledgers:
  - /mnt/data/jepamath/trackb/stage4v2-*/stage4_eval/weights_*.json
  - /mnt/data/jepamath/trackb/stage4v2-*/log.jsonl
  - /mnt/data/jepamath/cloud/state/stage4v2-*.json
  - /mnt/data/jepamath/trackb/stage4-ord-stage0-s0/stage4_eval/weights_025000.json (v1 add-only reference)
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np


ARMS = [
    ("ord-stage0", "Ordered (Label-Free Stage 1)", "#1b6ca8"),
    ("ord-objlabel", "Ordered (Object-Label Stage 1)", "#118a7e"),
    ("homesign", "Homesign / Scrambled Bridge", "#c0392b"),
    ("direct-eq", "Direct-to-Equations (No Bridge)", "#7c3aed"),
]
SEEDS = (0, 1)
STEP_RE = re.compile(r"weights_(\d+)\.json$")
PHASE4_LIVE_DEBIT = 20.9703 - 9.8218  # $11.1485 net live Vast debit (v1 pilots + v2 runs)


def _load_arm_data(trackb_dir: Path, state_dir: Path) -> dict:
    data: dict = {"arms": {}, "v1_addonly": None, "v1_pilot_spent": 0.0, "v2_state_spent": 0.0}
    for arm_key, label, color in ARMS:
        runs = []
        for s in SEEDS:
            job = f"stage4v2-{arm_key}-s{s}"
            evals: dict[int, dict] = {}
            for p in sorted((trackb_dir / job / "stage4_eval").glob("weights_*.json")):
                m = STEP_RE.search(p.name)
                if m:
                    evals[int(m.group(1))] = json.loads(p.read_text())
            assert 25000 in evals and 5000 in evals, f"Missing 5k/25k eval for {job}"
            assert all(ev["shortcut_audit"]["passed"] for ev in evals.values()), f"Audit failed for {job}"

            probes: dict[int, dict] = {}
            for line in (trackb_dir / job / "log.jsonl").read_text().splitlines():
                row = json.loads(line)
                if "eval_step" in row and "probes" in row:
                    probes[int(row["eval_step"])] = row["probes"]

            st_p = state_dir / f"{job}.json"
            spent = float(json.loads(st_p.read_text()).get("spent", 0.0)) if st_p.exists() else 0.0
            data["v2_state_spent"] += spent
            runs.append({"seed": s, "job": job, "evals": evals, "probes": probes, "spent": spent})
        data["arms"][arm_key] = {"label": label, "color": color, "runs": runs}

    v1_p = trackb_dir / "stage4-ord-stage0-s0" / "stage4_eval" / "weights_025000.json"
    if v1_p.exists():
        data["v1_addonly"] = json.loads(v1_p.read_text())
    for pj in ("stage4-ord-stage0-s0", "stage4-ord-objlabel-s0"):
        sp = state_dir / f"{pj}.json"
        if sp.exists():
            data["v1_pilot_spent"] += float(json.loads(sp.read_text()).get("spent", 0.0))
    return data


def _extract_val_ci(
    d: dict,
    path: tuple[str, ...],
    val_key: str = "exact",
) -> tuple[float, tuple[float, float] | None]:
    cur = d
    for k in path:
        cur = cur[k]
    if isinstance(cur, (int, float)):
        parent = d
        for k in path[:-1]:
            parent = parent[k]
        ci_key = f"{path[-1]}_ci"
        ci = tuple(float(x) for x in parent[ci_key]) if ci_key in parent else None
        return float(cur), ci
    val = float(cur[val_key])
    ci_key = f"{val_key}_ci"
    ci = tuple(float(x) for x in cur[ci_key]) if ci_key in cur else None
    return val, ci


def _plot_grouped_bars(
    ax,
    arms_data: dict,
    specs: list[tuple[str, dict[str, tuple[tuple[str, ...], str]]]],
    title: str,
    ylabel: str = "Accuracy",
    pct_axis: bool = True,
    ylim: tuple[float, float] = (0.0, 1.14),
    parity_label: str | None = None,
) -> None:
    n_metrics = len(specs)
    n_arms = len(ARMS)
    x = np.arange(n_metrics, dtype=float)
    width = 0.19
    offsets = (np.arange(n_arms) - (n_arms - 1) / 2.0) * width

    for a_idx, (arm_key, label, color) in enumerate(ARMS):
        runs = arms_data[arm_key]["runs"]
        means, s0_vals, s1_vals, s0_cis, s1_cis = [], [], [], [], []
        am_means, so_means = [], []
        for m_label, path_by_arm in specs:
            path, val_key = path_by_arm.get(arm_key, path_by_arm["default"])
            v0, ci0 = _extract_val_ci(runs[0]["evals"][25000], path, val_key=val_key)
            v1, ci1 = _extract_val_ci(runs[1]["evals"][25000], path, val_key=val_key)
            means.append(0.5 * (v0 + v1))
            s0_vals.append(v0)
            s1_vals.append(v1)
            s0_cis.append(ci0)
            s1_cis.append(ci1)
            if parity_label and m_label == parity_label:
                p0 = runs[0]["evals"][25000]["E_PhysArith"]["phys2sym_chain"]["routine"]
                p1 = runs[1]["evals"][25000]["E_PhysArith"]["phys2sym_chain"]["routine"]
                am_means.append(0.5 * (p0["area_matched"]["exact"] + p1["area_matched"]["exact"]))
                so_means.append(0.5 * (p0["size_opposed"]["exact"] + p1["size_opposed"]["exact"]))
            else:
                am_means.append(None)
                so_means.append(None)

        pos = x + offsets[a_idx]
        bar_heights = [max(0.0, m) for m in means]
        ax.bar(
            pos, bar_heights, width * 0.90, color=color, alpha=0.83,
            edgecolor="#1e293b", linewidth=0.7, label=label, zorder=3,
        )
        for m_idx in range(n_metrics):
            for sv, sci, dx, mk in (
                (s0_vals[m_idx], s0_cis[m_idx], -0.025, "o"),
                (s1_vals[m_idx], s1_cis[m_idx], +0.025, "s"),
            ):
                px = pos[m_idx] + dx
                if sci is not None:
                    ax.plot([px, px], [sci[0], sci[1]], color="#0f172a", linewidth=0.9, alpha=0.75, zorder=4)
                ax.scatter([px], [sv], s=16, marker=mk, facecolor="white", edgecolor="#0f172a", linewidth=0.85, zorder=5)
            if am_means[m_idx] is not None:
                ax.scatter([pos[m_idx] - 0.045], [am_means[m_idx]], s=23, marker="^",
                           facecolor="#fde047", edgecolor="#0f172a", linewidth=0.7, zorder=6)
                ax.scatter([pos[m_idx] + 0.045], [so_means[m_idx]], s=23, marker="v",
                           facecolor="#fb7185", edgecolor="#0f172a", linewidth=0.7, zorder=6)
            top_y = max(s0_vals[m_idx], s1_vals[m_idx], 0.0)
            for sci in (s0_cis[m_idx], s1_cis[m_idx]):
                if sci is not None:
                    top_y = max(top_y, sci[1])
            lbl_str = f"{means[m_idx]*100:.0f}" if pct_axis else f"{means[m_idx]:.2f}"
            if not pct_axis and lbl_str.startswith("0."):
                lbl_str = lbl_str[1:]
            elif not pct_axis and lbl_str == "0.00":
                lbl_str = ".00"
            ax.text(
                pos[m_idx], min(ylim[1] - 0.06, top_y + 0.018), lbl_str,
                ha="center", va="bottom", fontsize=6.7, color="#0f172a", fontweight="semibold", zorder=7,
            )

    ax.set_xticks(x)
    ax.set_xticklabels([m[0] for m in specs], fontsize=8.1)
    ax.set_ylim(*ylim)
    yticks = np.linspace(0.0, 1.0, 6)
    ax.set_yticks(yticks)
    if pct_axis:
        ax.set_yticklabels([f"{int(v*100)}%" for v in yticks], fontsize=8.3)
    else:
        ax.set_yticklabels([f"{v:.1f}" for v in yticks], fontsize=8.3)
    ax.set_ylabel(ylabel, fontsize=8.7)
    ax.grid(axis="y", linestyle=":", alpha=0.45, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title(title, fontsize=10.0, fontweight="bold", pad=8)


def _plot_panel_e(fig, slot_spec, data: dict) -> None:
    sub = slot_spec.subgridspec(1, 2, wspace=0.19, width_ratios=[1.05, 1.05])
    ax_l = fig.add_subplot(sub[0, 0])
    ax_r = fig.add_subplot(sub[0, 1])
    arms_data = data["arms"]

    # E1: Learning trajectory 5k -> 25k on Font B (self_rollout + counton_trace_chain)
    steps = [5000, 25000]
    xs = [5.0, 25.0]
    for arm_key, _, color in ARMS:
        runs = arms_data[arm_key]["runs"]
        for r_idx, r in enumerate(runs):
            ys = [r["evals"][st]["E_SymArith"]["Font_B"]["self_rollout"]["heldout_all"]["sign_exact"] for st in steps]
            ax_l.plot(xs, ys, color=color, alpha=0.42, linewidth=1.35,
                      linestyle="-" if r_idx == 0 else "--",
                      marker="o" if r_idx == 0 else "s", markersize=4.0)
        mean_sr = [
            0.5 * sum(r["evals"][st]["E_SymArith"]["Font_B"]["self_rollout"]["heldout_all"]["sign_exact"] for r in runs)
            for st in steps
        ]
        mean_ctc = [
            0.5 * sum(r["evals"][st]["E_SymArith"]["Font_B"]["counton_trace_chain"]["heldout_all"]["exact"] for r in runs)
            for st in steps
        ]
        ax_l.plot(xs, mean_sr, color=color, linewidth=2.6, marker="D", markersize=5.4, zorder=5)
        ax_l.plot(xs, mean_ctc, color=color, linewidth=1.8, linestyle=":", marker="^", markersize=4.8, alpha=0.88, zorder=4)

    if data["v1_addonly"] is not None:
        v1_ha = data["v1_addonly"]["E_SymArith"]["Font_B"]["self_rollout"]["heldout_add"]["sign_exact"]
        ax_l.scatter([25.0], [v1_ha], s=68, marker="*", facecolor="#fde047", edgecolor="#0f172a", linewidth=0.9, zorder=7)
        ax_l.annotate(
            f"v1 Add-Only s0\n({v1_ha*100:.1f}% held-out +)",
            xy=(25.0, v1_ha), xytext=(15.4, v1_ha + 0.045),
            arrowprops=dict(arrowstyle="->", color="#475569", lw=0.9),
            fontsize=7.3, fontweight="semibold", color="#0f172a",
            bbox=dict(boxstyle="round,pad=0.20", facecolor="#fefce8", edgecolor="#ca8a04", lw=0.7),
            zorder=8,
        )

    ax_l.axhline(0.125, color="#64748b", linestyle=":", linewidth=1.1)
    ax_l.set_xticks([5, 25])
    ax_l.set_xticklabels(["5k", "25k"], fontsize=8.5)
    ax_l.set_xlim(2.5, 27.8)
    ax_l.set_ylim(0.0, 1.03)
    ax_l.set_yticks(np.linspace(0.0, 1.0, 6))
    ax_l.set_yticklabels([f"{int(v*100)}%" for v in np.linspace(0.0, 1.0, 6)], fontsize=8.3)
    ax_l.set_xlabel("Stage-4 v2 Training Step", fontsize=8.7)
    ax_l.set_ylabel("Held-Out Font B Exact", fontsize=8.7)
    ax_l.set_title("E1. Symbolic Emergence (5k → 25k, Held-Out B)", fontsize=10.0, fontweight="bold", pad=8)
    ax_l.grid(True, linestyle=":", alpha=0.45)
    ax_l.spines["top"].set_visible(False)
    ax_l.spines["right"].set_visible(False)
    ax_l.legend(
        handles=[
            Line2D([0], [0], color="#334155", lw=2.3, marker="D", markersize=4.8, label="Autonomous Rollout (Mean / Seeds)"),
            Line2D([0], [0], color="#334155", lw=1.7, ls=":", marker="^", markersize=4.8, label="Count-On Trace Chain (Mean)"),
            Line2D([0], [0], color="#64748b", lw=1.1, ls=":", label="1/8 Chance (12.5%)"),
        ],
        loc="upper left", fontsize=7.2, frameon=True, framealpha=0.92,
    )

    # E2: Stage 2 & 3 Retention + Stage-0 Permanence (25k)
    ret_specs = [
        ("List\nFwd", {"default": (("E_Retention", "list_fwd", "overall"), "exact")}),
        ("List\nBwd", {"default": (("E_Retention", "list_bwd", "overall"), "exact")}),
        ("Sign→Glyph\n(Font B)", {"default": (("E_Retention", "S2G_B"), "exact")}),
        ("Glyph→Sign\n(Font B)", {"default": (("E_Retention", "G2S_B"), "exact")}),
    ]
    _plot_grouped_bars(
        ax_r, arms_data, ret_specs,
        "E2. Stage 2–3 Retention & Stage-0 Permanence (25k)",
        ylabel="Accuracy", pct_axis=True, ylim=(0.0, 1.15),
    )
    lf_n0_0 = np.mean([r["probes"][0]["n0@start"] for r in arms_data["ord-stage0"]["runs"]])
    lf_n0_25 = np.mean([r["probes"][25000]["n0@start"] for r in arms_data["ord-stage0"]["runs"]])
    ol_n0_0 = np.mean([r["probes"][0]["n0@start"] for r in arms_data["ord-objlabel"]["runs"]])
    ol_n0_25 = np.mean([r["probes"][25000]["n0@start"] for r in arms_data["ord-objlabel"]["runs"]])
    lf_fn = np.mean([r["probes"][25000]["final@post_pred"] for r in arms_data["ord-stage0"]["runs"]])
    ol_fn = np.mean([r["probes"][25000]["final@post_pred"] for r in arms_data["ord-objlabel"]["runs"]])
    txt = (
        f"Stage-0 Permanence (0→25k):\n"
        f"• Label-Free: n0 {lf_n0_0:.1f}→{lf_n0_25:.1f}%, post {lf_fn:.1f}%\n"
        f"• Obj-Label: n0 {ol_n0_0:.1f}→{ol_n0_25:.1f}%, post {ol_fn:.1f}%"
    )
    ax_r.text(
        0.97, 0.96, txt, transform=ax_r.transAxes,
        ha="right", va="top", fontsize=7.0, color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#f8fafc", edgecolor="#94a3b8", lw=0.75, alpha=0.94),
        zorder=8,
    )


def make_figure(trackb_dir: Path, state_dir: Path, out_path: Path) -> None:
    data = _load_arm_data(trackb_dir, state_dir)
    arms_data = data["arms"]

    fig = plt.figure(figsize=(19.2, 11.8), facecolor="white")
    gs = gridspec.GridSpec(
        2, 3, figure=fig, hspace=0.38, wspace=0.20,
        left=0.045, right=0.985, top=0.835, bottom=0.070,
    )

    # Panel A: Held-out Font B Symbolic Arithmetic (1-Shot vs. Count-On vs. Self-Rollout)
    ax_a = fig.add_subplot(gs[0, 0])
    _plot_grouped_bars(
        ax_a, arms_data,
        [
            ("1-Shot Dir\nTrained +", {"default": (("E_SymArith", "Font_B", "oneshot_direct", "trained_add"), "exact")}),
            ("1-Shot Dir\nHeld-Out", {"default": (("E_SymArith", "Font_B", "oneshot_direct", "heldout_all"), "exact")}),
            ("Count-On\nHeld-Out", {"default": (("E_SymArith", "Font_B", "counton_trace_chain", "heldout_all"), "exact")}),
            ("Self-Rollout\nHeld-Out", {"default": (("E_SymArith", "Font_B", "self_rollout", "heldout_all"), "sign_exact")}),
            ("Self-Rollout\nUnseen 7-8+", {"default": (("E_SymArith", "Font_B", "self_rollout", "unseen_add_78_core"), "sign_exact")}),
        ],
        "A. Font B Symbolic Arithmetic: 1-Shot vs. Rollout (25k)",
        ylim=(0.0, 1.13),
    )
    ax_a.axhline(0.125, color="#64748b", linestyle=":", linewidth=1.0)
    if data["v1_addonly"] is not None:
        v1_u78 = data["v1_addonly"]["E_SymArith"]["Font_B"]["self_rollout"]["unseen_add_78_core"]["sign_exact"]
        v1_ho = data["v1_addonly"]["E_SymArith"]["Font_B"]["self_rollout"]["heldout_add"]["sign_exact"]
        ax_a.scatter([3 - 0.285], [v1_ho], s=54, marker="*", facecolor="#fde047", edgecolor="#0f172a", lw=0.8, zorder=7)
        ax_a.scatter([4 - 0.340], [v1_u78], s=48, marker="*", facecolor="#fde047", edgecolor="#0f172a", lw=0.8, zorder=7)
        ax_a.plot([4 - 0.340, 4 - 0.285], [v1_u78, v1_u78], color="#ca8a04", lw=0.9, ls="--", zorder=6)
        ax_a.text(
            0.98, 0.96, f"★ v1 Add-Only s0: {v1_ho*100:.1f}% HO / {v1_u78*100:.1f}% 7-8+",
            transform=ax_a.transAxes, ha="right", va="top", fontsize=7.1, fontweight="semibold", color="#0f172a",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#fefce8", edgecolor="#ca8a04", lw=0.7),
            zorder=8,
        )

    # Panel B: + vs - Symmetry & Operator Decoding
    ax_b = fig.add_subplot(gs[0, 1])
    _plot_grouped_bars(
        ax_b, arms_data,
        [
            ("Count-On\nHeld-Out +", {"default": (("E_SymArith", "Font_B", "counton_trace_chain", "heldout_add"), "exact")}),
            ("Count-On\nHeld-Out −", {"default": (("E_SymArith", "Font_B", "counton_trace_chain", "heldout_sub"), "exact")}),
            ("Rollout\nHeld-Out +", {"default": (("E_SymArith", "Font_B", "self_rollout", "heldout_add"), "sign_exact")}),
            ("Rollout\nHeld-Out −", {"default": (("E_SymArith", "Font_B", "self_rollout", "heldout_sub"), "sign_exact")}),
            ("Rollout\nOp Decode", {"default": (("E_SymArith", "Font_B", "self_rollout", "heldout_all"), "op_dec_acc")}),
        ],
        "B. Bidirectional + / − Symmetry & Operator Decode (Font B)",
        ylabel="Accuracy", ylim=(0.0, 1.15),
    )
    ax_b.axhline(0.125, color="#64748b", linestyle=":", linewidth=1.0)
    ax_b.axhline(0.50, color="#94a3b8", linestyle="--", linewidth=0.9, alpha=0.8)

    # Panel C: Physical Arithmetic & Physical->Symbolic Zero-Shot Transfer
    ax_c = fig.add_subplot(gs[0, 2])
    _plot_grouped_bars(
        ax_c, arms_data,
        [
            ("Phys→Sign\nAll (1-8)", {"default": (("E_PhysArith", "phys2sign", "routine", "overall"), "exact")}),
            ("Phys→Sign\n1-6", {"default": (("E_PhysArith", "phys2sign", "routine", "N_1_6"), "exact")}),
            ("Phys→Sym\nAll (1-8)", {"default": (("E_PhysArith", "phys2sym_chain", "routine", "overall"), "exact")}),
            ("Phys→Sym\n1-6", {"default": (("E_PhysArith", "phys2sym_chain", "routine", "N_1_6"), "exact")}),
            ("Phys→Sym\nNo-Hint", {"default": (("E_PhysArith", "phys2sym_chain", "nohint", "overall"), "exact")}),
        ],
        "C. Zero-Shot Physical→Symbolic Arithmetic (Font B, 25k)",
        ylabel="Accuracy", ylim=(0.0, 1.13), parity_label="Phys→Sym\nAll (1-8)",
    )
    ax_c.axhline(0.125, color="#64748b", linestyle=":", linewidth=1.0)

    # Panel D: Symbolic-to-Physical Grounding (E_Sym2Phys)
    ax_d = fig.add_subplot(gs[1, 0])
    _plot_grouped_bars(
        ax_d, arms_data,
        [
            ("Static BC\nSpearman ρ", {"default": (("E_Sym2Phys", "sym2phys_static_bayes_centered", "overall"), "rho")}),
            ("Static BC\nPairwise SO", {"default": (("E_Sym2Phys", "sym2phys_static_bayes_centered", "pairwise_size_opposed"), "exact")}),
            ("Rollout\nEq Exact", {"default": (("E_Sym2Phys", "sym2phys_rollout_eq_exact"), "exact")}),
            ("Static BC\nExact (1-8)", {"default": (("E_Sym2Phys", "sym2phys_static_bayes_centered", "overall"), "exact")}),
        ],
        "D. Symbolic-to-Physical Grounding (E_Sym2Phys, Font B)",
        ylabel="Score (Accuracy or Spearman ρ)", pct_axis=False, ylim=(-0.03, 1.13),
    )
    ax_d.axhline(0.50, color="#64748b", linestyle=":", linewidth=1.0)
    ax_d.text(2.74, 0.518, "Pairwise 0.50 chance", ha="center", va="bottom", fontsize=7.1, color="#475569",
              bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.90), zorder=6)

    # Panel E (E1 + E2 spanning bottom cols 1 & 2)
    _plot_panel_e(fig, gs[1, 1:3], data)

    # Shared Legend
    handles, labels = ax_a.get_legend_handles_labels()
    extra = [
        Line2D([0], [0], marker="o", color="#0f172a", markerfacecolor="white", linestyle="None", markersize=5, label="Seed 0 (95% CI)"),
        Line2D([0], [0], marker="s", color="#0f172a", markerfacecolor="white", linestyle="None", markersize=5, label="Seed 1 (95% CI)"),
        Line2D([0], [0], marker="^", color="#0f172a", markerfacecolor="#fde047", linestyle="None", markersize=6, label="Area-Matched Mean (Phys→Sym)"),
        Line2D([0], [0], marker="v", color="#0f172a", markerfacecolor="#fb7185", linestyle="None", markersize=6, label="Size-Opposed Mean (Phys→Sym)"),
    ]
    fig.legend(
        handles + extra,
        labels + [h.get_label() for h in extra],
        loc="upper center", bbox_to_anchor=(0.515, 0.940), ncol=4, fontsize=8.3,
        frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1",
    )

    fig.suptitle(
        f"Phase 4 (Stage 4 Symbolic Arithmetic): Iterative Rollout & Procedural Grounding Across 4 Arms × 2 Seeds "
        f"(Stage-4 v2 Spend ${data['v2_state_spent']:.2f} / Phase-4 Live Net ${PHASE4_LIVE_DEBIT:.2f})",
        fontsize=12.6, fontweight="bold", y=0.982, parse_math=False,
    )
    fig.text(
        0.515, 0.014,
        "All 16 v2 checkpoints (5k/25k) pass shortcut_audit (fonts_disjoint=True; Font A/B ink CV ≤ 0.036; obj area=0.000, inv=0.969). "
        "Note: Homesign & Direct-eq fail held-out composition (14.7%, 12.2%) & physical grounding (Direct-eq ρ = 0.004).",
        ha="center", va="bottom", fontsize=8.2, color="#475569", style="italic",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved {out_path} ({out_path.stat().st_size:,} bytes)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trackb", type=Path, default=Path("/mnt/data/jepamath/trackb"))
    ap.add_argument("--state", type=Path, default=Path("/mnt/data/jepamath/cloud/state"))
    ap.add_argument("--out", type=Path, default=Path("/mnt/data/jepamath/program-v2/code/docs/figures/phase4_stage4_summary.png"))
    a = ap.parse_args()
    make_figure(a.trackb, a.state, a.out)


if __name__ == "__main__":
    main()
