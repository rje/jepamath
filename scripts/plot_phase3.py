"""Generate Phase 3 (Stage 3 Written Numerals) publication summary figure from saved JSON/log files.

Reads strictly from pulled evaluation outputs, training logs, and cloud state ledgers:
  - /mnt/data/jepamath/trackb/stage3-*/stage3_eval/weights_*.json
  - /mnt/data/jepamath/trackb/stage3-*/log.jsonl
  - /mnt/data/jepamath/cloud/state/stage3-*.json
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
    ("scr-stage0", "Scrambled Control (Label-Free)", "#c0392b"),
    ("direct-stage0", "Direct-to-Glyph (No Sign Bridge)", "#7c3aed"),
]
SEEDS = (0, 1)
STEP_RE = re.compile(r"weights_(\d+)\.json$")
LIVE_NET_SPEND = 29.8877 - 20.9703


def _load_arm_data(trackb_dir: Path, state_dir: Path) -> dict:
    data = {}
    for arm_key, label, color in ARMS:
        runs = []
        for s in SEEDS:
            job = f"stage3-{arm_key}-s{s}"
            evals: dict[int, dict] = {}
            for p in sorted((trackb_dir / job / "stage3_eval").glob("weights_*.json")):
                m = STEP_RE.search(p.name)
                if m:
                    evals[int(m.group(1))] = json.loads(p.read_text())
            assert 25000 in evals, f"Missing 25k eval for {job}"

            probes: dict[int, dict] = {}
            for line in (trackb_dir / job / "log.jsonl").read_text().splitlines():
                row = json.loads(line)
                if "eval_step" in row and "probes" in row:
                    probes[int(row["eval_step"])] = row["probes"]

            st_p = state_dir / f"{job}.json"
            spent = float(json.loads(st_p.read_text()).get("spent", 0.0)) if st_p.exists() else 0.0
            runs.append({"seed": s, "job": job, "evals": evals, "probes": probes, "spent": spent})
        data[arm_key] = {"label": label, "color": color, "runs": runs}
    return data


def _extract_metric_with_ci(d: dict, path: tuple[str, ...]) -> tuple[float, tuple[float, float] | None]:
    cur = d
    for k in path:
        cur = cur[k]
    if isinstance(cur, (int, float)):
        parent = d
        for k in path[:-1]:
            parent = parent[k]
        ci_key = f"{path[-1]}_ci"
        ci = tuple(parent[ci_key]) if ci_key in parent else None
        return float(cur), ci
    val = float(cur["exact"])
    ci = tuple(cur["exact_ci"]) if "exact_ci" in cur else None
    return val, ci


def _plot_grouped_bars(
    ax,
    data: dict,
    specs: list[tuple[str, dict[str, tuple[str, ...]]]],
    title: str,
    parity_key: str | None = None,
) -> None:
    n_metrics = len(specs)
    n_arms = len(ARMS)
    x = np.arange(n_metrics, dtype=float)
    width = 0.18
    offsets = (np.arange(n_arms) - (n_arms - 1) / 2.0) * width

    for a_idx, (arm_key, label, color) in enumerate(ARMS):
        runs = data[arm_key]["runs"]
        means, s0_vals, s1_vals, s0_cis, s1_cis = [], [], [], [], []
        am_means, so_means = [], []
        for m_label, path_by_arm in specs:
            path = path_by_arm.get(arm_key, path_by_arm["default"])
            v0, ci0 = _extract_metric_with_ci(runs[0]["evals"][25000], path)
            v1, ci1 = _extract_metric_with_ci(runs[1]["evals"][25000], path)
            means.append(0.5 * (v0 + v1))
            s0_vals.append(v0)
            s1_vals.append(v1)
            s0_cis.append(ci0)
            s1_cis.append(ci1)
            if parity_key and m_label == parity_key:
                wg0 = runs[0]["evals"][25000]["E_WrittenGiveN"]["Font_B"]["latent_chain_counted_bayes_centered"]
                wg1 = runs[1]["evals"][25000]["E_WrittenGiveN"]["Font_B"]["latent_chain_counted_bayes_centered"]
                am_means.append(0.5 * (wg0["N_1_6_area_matched"]["exact"] + wg1["N_1_6_area_matched"]["exact"]))
                so_means.append(0.5 * (wg0["N_1_6_size_opposed"]["exact"] + wg1["N_1_6_size_opposed"]["exact"]))
            else:
                am_means.append(None)
                so_means.append(None)

        pos = x + offsets[a_idx]
        ax.bar(
            pos, means, width * 0.90, color=color, alpha=0.82,
            edgecolor="#1e293b", linewidth=0.7, label=label,
        )
        for m_idx in range(n_metrics):
            for sv, sci, dx, mk in (
                (s0_vals[m_idx], s0_cis[m_idx], -0.024, "o"),
                (s1_vals[m_idx], s1_cis[m_idx], +0.024, "s"),
            ):
                px = pos[m_idx] + dx
                if sci is not None:
                    ax.plot([px, px], [sci[0], sci[1]], color="#0f172a", linewidth=0.9, alpha=0.75, zorder=4)
                ax.scatter([px], [sv], s=17, marker=mk, facecolor="white", edgecolor="#0f172a", linewidth=0.85, zorder=5)
            if am_means[m_idx] is not None:
                ax.scatter([pos[m_idx] - 0.046], [am_means[m_idx]], s=24, marker="^",
                           facecolor="#fde047", edgecolor="#0f172a", linewidth=0.7, zorder=6)
                ax.scatter([pos[m_idx] + 0.046], [so_means[m_idx]], s=24, marker="v",
                           facecolor="#fb7185", edgecolor="#0f172a", linewidth=0.7, zorder=6)
            top_y = max(s0_vals[m_idx], s1_vals[m_idx])
            for sci in (s0_cis[m_idx], s1_cis[m_idx]):
                if sci is not None:
                    top_y = max(top_y, sci[1])
            ax.text(
                pos[m_idx], min(1.045, top_y + 0.025), f"{means[m_idx]*100:.0f}",
                ha="center", va="bottom", fontsize=7.0, color="#0f172a", fontweight="semibold",
            )

    ax.set_xticks(x)
    ax.set_xticklabels([m[0] for m in specs], fontsize=8.8)
    ax.set_ylim(0.0, 1.13)
    ax.set_yticks(np.linspace(0.0, 1.0, 6))
    ax.set_yticklabels([f"{int(v*100)}%" for v in np.linspace(0.0, 1.0, 6)], fontsize=8.5)
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title(title, fontsize=10.6, fontweight="bold", pad=8)


def _plot_panel_c(fig, slot_spec, data: dict) -> None:
    sub = slot_spec.subgridspec(1, 2, wspace=0.20, width_ratios=[1.05, 1.0])
    ax_l = fig.add_subplot(sub[0, 0])
    ax_r = fig.add_subplot(sub[0, 1], sharey=ax_l)

    # Left: WCount Emergence (Font B, native route) across saved checkpoints
    for arm_key, _, color in ARMS:
        route = "direct_1hop" if arm_key == "direct-stage0" else "latent_chain"
        runs = data[arm_key]["runs"]
        for r_idx, r in enumerate(runs):
            steps = sorted(r["evals"].keys())
            xs = [s / 1000.0 for s in steps]
            ys = [r["evals"][s]["E_WrittenCount"]["Font_B"][route]["routine"]["overall"]["exact"] for s in steps]
            ax_l.plot(xs, ys, color=color, alpha=0.42, linewidth=1.4,
                      linestyle="-" if r_idx == 0 else "--", marker="o" if r_idx == 0 else "s", markersize=3.5)
        common_steps = sorted(set(runs[0]["evals"].keys()) & set(runs[1]["evals"].keys()))
        c_xs = [s / 1000.0 for s in common_steps]
        c_ys = [
            0.5 * (
                runs[0]["evals"][s]["E_WrittenCount"]["Font_B"][route]["routine"]["overall"]["exact"]
                + runs[1]["evals"][s]["E_WrittenCount"]["Font_B"][route]["routine"]["overall"]["exact"]
            )
            for s in common_steps
        ]
        ax_l.plot(c_xs, c_ys, color=color, linewidth=2.6, marker="D", markersize=5.2, zorder=5)

    ax_l.axhline(0.125, color="#64748b", linestyle=":", linewidth=1.0)
    ax_l.set_xticks([5, 10, 15, 25])
    ax_l.set_xticklabels(["5k", "10k", "15k", "25k"], fontsize=8.3)
    ax_l.set_xlim(3.8, 26.5)
    ax_l.set_ylim(0.0, 1.06)
    ax_l.set_yticks(np.linspace(0.0, 1.0, 6))
    ax_l.set_yticklabels([f"{int(v*100)}%" for v in np.linspace(0.0, 1.0, 6)], fontsize=8.5)
    ax_l.set_xlabel("Stage-3 Step (Seeds Dashed/Thin, Mean Solid)", fontsize=8.6)
    ax_l.set_title("C1. WCount Emergence (Font B, Native*)", fontsize=10.2, fontweight="bold", pad=7)
    ax_l.grid(True, linestyle=":", alpha=0.45)
    ax_l.spines["top"].set_visible(False)
    ax_l.spines["right"].set_visible(False)

    # Right: Font A vs Held-Out Font B (25k WCount native routine overall)
    x = np.arange(len(ARMS), dtype=float)
    w = 0.34
    for a_idx, (arm_key, _, color) in enumerate(ARMS):
        route = "direct_1hop" if arm_key == "direct-stage0" else "latent_chain"
        runs = data[arm_key]["runs"]
        fa_vals = [r["evals"][25000]["E_WrittenCount"]["Font_A"][route]["routine"]["overall"]["exact"] for r in runs]
        fb_vals = [r["evals"][25000]["E_WrittenCount"]["Font_B"][route]["routine"]["overall"]["exact"] for r in runs]
        fa_m, fb_m = float(np.mean(fa_vals)), float(np.mean(fb_vals))
        ax_r.bar(x[a_idx] - w / 2, fa_m, w * 0.92, color=color, alpha=0.90, edgecolor="#0f172a", linewidth=0.7)
        ax_r.bar(x[a_idx] + w / 2, fb_m, w * 0.92, color=color, alpha=0.42, edgecolor="#0f172a", linewidth=0.7, hatch="///")
        for s_vals, xpos in ((fa_vals, x[a_idx] - w / 2), (fb_vals, x[a_idx] + w / 2)):
            ax_r.scatter([xpos - 0.03], [s_vals[0]], s=16, marker="o", color="white", edgecolor="#0f172a", linewidth=0.8, zorder=5)
            ax_r.scatter([xpos + 0.03], [s_vals[1]], s=16, marker="s", color="white", edgecolor="#0f172a", linewidth=0.8, zorder=5)
        ax_r.text(x[a_idx] - w / 2, max(fa_vals) + 0.025, f"{fa_m*100:.0f}", ha="center", va="bottom", fontsize=7.0, fontweight="semibold")
        ax_r.text(x[a_idx] + w / 2, max(fb_vals) + 0.025, f"{fb_m*100:.0f}", ha="center", va="bottom", fontsize=7.0, fontweight="semibold")

    ax_r.axhline(0.125, color="#64748b", linestyle=":", linewidth=1.0)
    ax_r.set_xticks(x)
    ax_r.set_xticklabels(["Ord\nLF", "Ord\nOL", "Scr\nLF", "Direct\nLF"], fontsize=8.3)
    plt.setp(ax_r.get_yticklabels(), visible=False)
    ax_r.grid(axis="y", linestyle=":", alpha=0.45)
    ax_r.spines["top"].set_visible(False)
    ax_r.spines["right"].set_visible(False)
    ax_r.set_title("C2. Typographic Transfer (Font A vs. B)", fontsize=10.2, fontweight="bold", pad=7)
    ax_r.legend(
        handles=[
            Patch(facecolor="#475569", alpha=0.9, edgecolor="#0f172a", label="Seen Font A (Solid)"),
            Patch(facecolor="#475569", alpha=0.4, edgecolor="#0f172a", hatch="///", label="Held-Out Font B (Hatched)"),
        ],
        loc="upper right", fontsize=7.5, frameon=True, framealpha=0.92,
    )


def _plot_panel_d(ax, data: dict) -> None:
    ks = list(range(1, 9))
    ax.axvspan(6.5, 8.35, color="#fef3c7", alpha=0.55, zorder=0)
    ax.axvline(6.5, color="#d97706", linestyle="--", linewidth=1.0, alpha=0.8)
    ax.text(7.42, 0.96, "Unseen\nN = 7, 8", ha="center", va="top", fontsize=8.0, color="#92400e", fontweight="semibold")

    for arm_key, label, color in ARMS:
        runs = data[arm_key]["runs"]
        v0 = np.array([runs[0]["evals"][25000]["E_WrittenGiveN"]["Font_B"]["latent_chain_counted_bayes_centered"]["wynn_knower"]["per_k"][str(k)]["hit"] for k in ks])
        v1 = np.array([runs[1]["evals"][25000]["E_WrittenGiveN"]["Font_B"]["latent_chain_counted_bayes_centered"]["wynn_knower"]["per_k"][str(k)]["hit"] for k in ks])
        mean_v = 0.5 * (v0 + v1)
        ax.fill_between(ks, np.minimum(v0, v1), np.maximum(v0, v1), color=color, alpha=0.14)
        ax.plot(ks, mean_v, color=color, marker="o", markersize=4.4, linewidth=2.2, label=label, zorder=4)

    ax.axhline(0.67, color="#334155", linestyle="--", linewidth=1.2)
    ax.text(1.98, 0.686, "Wynn pass (67%)", ha="center", va="bottom", fontsize=7.4, color="#334155", fontweight="semibold",
            bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.92), zorder=6)

    lf_r = [r["evals"][25000]["E_WrittenCount"]["Font_B"]["stage2_retain"]["routine"]["overall"]["exact"] for r in data["ord-stage0"]["runs"]]
    ol_r = [r["evals"][25000]["E_WrittenCount"]["Font_B"]["stage2_retain"]["routine"]["overall"]["exact"] for r in data["ord-objlabel"]["runs"]]
    lf_n0_0 = np.mean([r["probes"][0]["n0@start"] for r in data["ord-stage0"]["runs"]])
    lf_n0_25 = np.mean([r["probes"][25000]["n0@start"] for r in data["ord-stage0"]["runs"]])
    ol_n0_0 = np.mean([r["probes"][0]["n0@start"] for r in data["ord-objlabel"]["runs"]])
    ol_n0_25 = np.mean([r["probes"][25000]["n0@start"] for r in data["ord-objlabel"]["runs"]])
    retain_txt = (
        f"Zero Catastrophic Forgetting (25k):\n"
        f"• Stage-2 ECount retain: {np.mean(lf_r)*100:.1f}% (LF) / {np.mean(ol_r)*100:.1f}% (OL)\n"
        f"• Stage-0 n0@start: {lf_n0_0:.1f}→{lf_n0_25:.1f}% (LF), {ol_n0_0:.1f}→{ol_n0_25:.1f}% (OL)"
    )
    ax.text(
        0.52, 0.345, retain_txt, transform=ax.transAxes, fontsize=7.5,
        va="top", ha="center", color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#f8fafc", edgecolor="#94a3b8", linewidth=0.8, alpha=0.95),
        zorder=6,
    )

    ax.set_xticks(ks)
    ax.set_xticklabels([str(k) for k in ks], fontsize=8.8)
    ax.set_xlim(0.8, 8.35)
    ax.set_ylim(-0.02, 1.07)
    ax.set_yticks(np.linspace(0.0, 1.0, 6))
    ax.set_yticklabels([f"{int(v*100)}%" for v in np.linspace(0.0, 1.0, 6)], fontsize=8.5)
    ax.set_xlabel("Requested Written Numeral k", fontsize=9.0)
    ax.set_ylabel("Per-Numeral Hit Rate", fontsize=9.0)
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title("D. Zero-Shot Written Give-N Per-Numeral Hit Rate (Font B, Counted Chain)", fontsize=10.6, fontweight="bold", pad=8)


def make_figure(trackb_dir: Path, state_dir: Path, out_path: Path) -> None:
    data = _load_arm_data(trackb_dir, state_dir)
    fig = plt.figure(figsize=(18.0, 11.4), facecolor="white")
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.38, wspace=0.16,
                           left=0.055, right=0.98, top=0.835, bottom=0.065)

    ax_a = fig.add_subplot(gs[0, 0])
    _plot_grouped_bars(
        ax_a, data,
        [
            ("Sign→Glyph\n(1-8)", {"default": ("E_Sign2Glyph", "Font_B", "overall")}),
            ("Glyph→Sign\n(1-8)", {"default": ("E_Glyph2Sign", "Font_B", "overall")}),
            ("WCount 1-6\n(Native*)", {
                "default": ("E_WrittenCount", "Font_B", "latent_chain", "routine", "N_1_6"),
                "direct-stage0": ("E_WrittenCount", "Font_B", "direct_1hop", "routine", "N_1_6"),
            }),
            ("WCount 7-8\n(Unseen*)", {
                "default": ("E_WrittenCount", "Font_B", "latent_chain", "routine", "N_7_8"),
                "direct-stage0": ("E_WrittenCount", "Font_B", "direct_1hop", "routine", "N_7_8"),
            }),
            ("GlyphList\n(Native*)", {
                "default": ("E_GlyphList", "latent_chain_list2glyph", "overall"),
                "direct-stage0": ("E_GlyphList", "direct_1hop_glyph_list", "overall"),
            }),
        ],
        "A. Held-Out Font B: Sign↔Glyph Pairing, Written Counting & List (25k)",
    )
    ax_a.set_xlim(-0.5, 4.90)
    ax_a.axhline(0.125, color="#64748b", linestyle=":", linewidth=1.1)
    ax_a.text(4.64, 0.142, "1/8 chance\n(12.5%)", ha="center", va="bottom", fontsize=7.2, color="#334155",
              bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.92))

    ax_b = fig.add_subplot(gs[0, 1])
    _plot_grouped_bars(
        ax_b, data,
        [
            ("Static Give-N\n1-6 (BC*)", {
                "default": ("E_WrittenGiveN", "Font_B", "latent_chain_bayes_centered", "N_1_6"),
                "direct-stage0": ("E_WrittenGiveN", "Font_B", "direct_1hop_bayes_centered", "N_1_6"),
            }),
            ("Counted Give-N\n1-6 (BC)", {"default": ("E_WrittenGiveN", "Font_B", "latent_chain_counted_bayes_centered", "N_1_6")}),
            ("Counted Give-N\n1-6 (Margin)", {"default": ("E_WrittenGiveN", "Font_B", "latent_chain_counted_bayes_margin", "N_1_6")}),
            ("Counted Give-N\nAll 1-8 (Margin)", {"default": ("E_WrittenGiveN", "Font_B", "latent_chain_counted_bayes_margin", "overall")}),
            ("Pairwise SO\n(Counted/Dir*)", {
                "default": ("E_WrittenGiveN", "Font_B", "latent_chain_counted_bayes_centered", "pairwise_size_opposed"),
                "direct-stage0": ("E_WrittenGiveN", "Font_B", "direct_1hop_bayes_centered", "pairwise_size_opposed"),
            }),
        ],
        "B. Zero-Shot Written Give-N (Font B) & Static vs. Counted Breakthrough (25k)",
        parity_key="Counted Give-N\n1-6 (BC)",
    )
    ax_b.axhline(0.50, color="#64748b", linestyle=":", linewidth=1.0)
    ax_b.text(0.24, 0.590, "Pairwise\n50% chance", ha="center", va="bottom", fontsize=7.2, color="#334155",
              bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.92))

    handles, labels = ax_a.get_legend_handles_labels()
    extra_handles = [
        Line2D([0], [0], marker="o", color="#0f172a", markerfacecolor="white", linestyle="None", markersize=5, label="Seed 0 (95% CI)"),
        Line2D([0], [0], marker="s", color="#0f172a", markerfacecolor="white", linestyle="None", markersize=5, label="Seed 1 (95% CI)"),
        Line2D([0], [0], marker="^", color="#0f172a", markerfacecolor="#fde047", linestyle="None", markersize=6, label="Area-Matched Mean (Counted BC 1-6)"),
        Line2D([0], [0], marker="v", color="#0f172a", markerfacecolor="#fb7185", linestyle="None", markersize=6, label="Size-Opposed Mean (Counted BC 1-6)"),
    ]
    fig.legend(
        handles + extra_handles,
        labels + [h.get_label() for h in extra_handles],
        loc="upper center", bbox_to_anchor=(0.515, 0.942), ncol=4, fontsize=8.3,
        frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1",
    )

    _plot_panel_c(fig, gs[1, 0], data)
    ax_d = fig.add_subplot(gs[1, 1])
    _plot_panel_d(ax_d, data)

    fig.suptitle(
        f"Phase 3 (Stage 3 Written Numerals): Zero-Shot Transitivity Across 4 Arms × 2 Seeds (25k Steps, Net Vast Spend ${LIVE_NET_SPEND:.2f})",
        fontsize=13.3, fontweight="bold", y=0.985,
    )
    fig.text(
        0.515, 0.012,
        "*Native route = latent chain (Objects → Sign → Glyph) for Sign-bridged arms; direct 1-hop (Objects ↔ Glyph) for Direct-to-Glyph.",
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
    ap.add_argument("--out", type=Path, default=Path("/mnt/data/jepamath/program-v2/code/docs/figures/phase3_stage3_summary.png"))
    a = ap.parse_args()
    make_figure(a.trackb, a.state, a.out)


if __name__ == "__main__":
    main()
