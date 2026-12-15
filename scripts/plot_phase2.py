"""Generate Phase 2 (Stage 2 stage2f) publication summary figure from saved JSON/log files.

Reads strictly from pulled evaluation outputs, training logs, and cloud state ledgers:
  - /mnt/data/jepamath/trackb/stage2f-*/stage2_eval/weights_*.json
  - /mnt/data/jepamath/trackb/stage2f-*/log.jsonl
  - /mnt/data/jepamath/cloud/state/stage2f-*.json
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np


ARMS = [
    ("ord-stage0", "Ordered\n(Label-Free Stage 1)", "#1b6ca8"),
    ("ord-objlabel", "Ordered\n(Object-Label Stage 1)", "#118a7e"),
    ("ord-plain", "Ordered\n(Plain JEPA)", "#d97706"),
    ("scr-stage0", "Scrambled\n(Label-Free Stage 1)", "#c0392b"),
]
SEEDS = (0, 1)
CKPT_STEPS = (5000, 10000, 15000, 20000, 35000)


def _load_arm_data(trackb_dir: Path, state_dir: Path) -> dict:
    data = {}
    for arm_key, label, color in ARMS:
        runs = []
        for s in SEEDS:
            job = f"stage2f-{arm_key}-s{s}"
            evals = {}
            for step in CKPT_STEPS:
                p = trackb_dir / job / "stage2_eval" / f"weights_{step:06d}.json"
                evals[step] = json.loads(p.read_text())
            probes = {}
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
        # e.g. pairwise_size_opposed + pairwise_size_opposed_ci in parent
        parent = d
        for k in path[:-1]:
            parent = parent[k]
        ci_key = f"{path[-1]}_ci"
        ci = tuple(parent[ci_key]) if ci_key in parent else None
        return float(cur), ci
    val = float(cur["exact"])
    ci = tuple(cur["exact_ci"]) if "exact_ci" in cur else None
    return val, ci


def _plot_grouped_bars(ax, data: dict, metrics: list[tuple[str, tuple[str, ...]]],
                       title: str, parity_metrics: set[str] | None = None) -> None:
    n_metrics = len(metrics)
    n_arms = len(ARMS)
    x = np.arange(n_metrics, dtype=float)
    width = 0.18
    offsets = (np.arange(n_arms) - (n_arms - 1) / 2.0) * width

    for a_idx, (arm_key, label, color) in enumerate(ARMS):
        runs = data[arm_key]["runs"]
        means = []
        s0_vals, s1_vals = [], []
        s0_cis, s1_cis = [], []
        am_means, so_means = [], []
        for m_label, path in metrics:
            v0, ci0 = _extract_metric_with_ci(runs[0]["evals"][35000], path)
            v1, ci1 = _extract_metric_with_ci(runs[1]["evals"][35000], path)
            means.append(0.5 * (v0 + v1))
            s0_vals.append(v0)
            s1_vals.append(v1)
            s0_cis.append(ci0)
            s1_cis.append(ci1)
            if parity_metrics and m_label in parity_metrics:
                gkey = path[1]
                am0 = runs[0]["evals"][35000]["E_GiveN"][gkey]["N_1_6_area_matched"]["exact"]
                am1 = runs[1]["evals"][35000]["E_GiveN"][gkey]["N_1_6_area_matched"]["exact"]
                so0 = runs[0]["evals"][35000]["E_GiveN"][gkey]["N_1_6_size_opposed"]["exact"]
                so1 = runs[1]["evals"][35000]["E_GiveN"][gkey]["N_1_6_size_opposed"]["exact"]
                am_means.append(0.5 * (am0 + am1))
                so_means.append(0.5 * (so0 + so1))
            else:
                am_means.append(None)
                so_means.append(None)

        pos = x + offsets[a_idx]
        short_name = label.replace("\n", " ")
        bars = ax.bar(pos, means, width * 0.90, color=color, alpha=0.82, edgecolor="#1e293b", linewidth=0.7,
                      label=short_name)
        for m_idx in range(n_metrics):
            for s_idx, (sv, sci, dx, mk) in enumerate([
                (s0_vals[m_idx], s0_cis[m_idx], -0.025, "o"),
                (s1_vals[m_idx], s1_cis[m_idx], +0.025, "s"),
            ]):
                px = pos[m_idx] + dx
                if sci is not None:
                    ax.plot([px, px], [sci[0], sci[1]], color="#0f172a", linewidth=0.9, alpha=0.75, zorder=4)
                ax.scatter([px], [sv], s=18, marker=mk, facecolor="white", edgecolor="#0f172a",
                           linewidth=0.9, zorder=5)
            if am_means[m_idx] is not None:
                ax.scatter([pos[m_idx] - 0.045], [am_means[m_idx]], s=24, marker="^",
                           facecolor="#fde047", edgecolor="#0f172a", linewidth=0.7, zorder=6)
                ax.scatter([pos[m_idx] + 0.045], [so_means[m_idx]], s=24, marker="v",
                           facecolor="#fb7185", edgecolor="#0f172a", linewidth=0.7, zorder=6)
            # Numeric label above top CI/seed point
            top_y = max(s0_vals[m_idx], s1_vals[m_idx])
            for sci in (s0_cis[m_idx], s1_cis[m_idx]):
                if sci is not None:
                    top_y = max(top_y, sci[1])
            ax.text(pos[m_idx], min(1.04, top_y + 0.028), f"{means[m_idx]*100:.0f}",
                    ha="center", va="bottom", fontsize=7.0, color="#0f172a", fontweight="semibold")

    ax.set_xticks(x)
    ax.set_xticklabels([m[0] for m in metrics], fontsize=9)
    ax.set_ylim(0.0, 1.13)
    ax.set_yticks(np.linspace(0.0, 1.0, 6))
    ax.set_yticklabels([f"{int(v*100)}%" for v in np.linspace(0.0, 1.0, 6)], fontsize=8.5)
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title(title, fontsize=11, fontweight="bold", pad=8)


def _short_knower(lbl: str) -> str:
    if lbl == "non-knower":
        return "NK"
    if lbl == "CP-knower":
        return "CP"
    return lbl.replace("-knower", "K")


def _plot_panel_c(fig, slot_spec, data: dict) -> None:
    sub = slot_spec.subgridspec(1, 3, wspace=0.14)
    xs = [s // 1000 for s in CKPT_STEPS]
    sub_specs = [
        ("E-Count Unseen N=7,8", ("E_Count", "routine", "N_7_8"), None),
        ("Give-N Bayes Cent. 1-6", ("E_GiveN", "bayes_centered", "N_1_6"), "bayes_centered"),
        ("Give-N Transfer Check 1-6", ("E_GiveN", "transfer_check", "N_1_6"), "transfer_check"),
    ]
    axes = []
    for idx, (stitle, path, wynn_mode) in enumerate(sub_specs):
        ax = fig.add_subplot(sub[0, idx], sharey=axes[0] if axes else None)
        axes.append(ax)
        for a_idx, (arm_key, _, color) in enumerate(ARMS):
            runs = data[arm_key]["runs"]
            vals0 = [_extract_metric_with_ci(runs[0]["evals"][s], path)[0] for s in CKPT_STEPS]
            vals1 = [_extract_metric_with_ci(runs[1]["evals"][s], path)[0] for s in CKPT_STEPS]
            mean_v = 0.5 * (np.array(vals0) + np.array(vals1))
            lo_v = np.minimum(vals0, vals1)
            hi_v = np.maximum(vals0, vals1)
            ax.fill_between(xs, lo_v, hi_v, color=color, alpha=0.15)
            ax.plot(xs, mean_v, color=color, marker="o", markersize=4.0, linewidth=2.0, zorder=3)
            if wynn_mode is not None and arm_key in ("ord-objlabel", "ord-stage0", "scr-stage0"):
                # Annotate end-of-training (35k) knower stage + clean start progression without overlaps
                k_start0 = _short_knower(runs[0]["evals"][CKPT_STEPS[0]]["E_GiveN"][wynn_mode]["wynn_knower"]["level_label"])
                k_start1 = _short_knower(runs[1]["evals"][CKPT_STEPS[0]]["E_GiveN"][wynn_mode]["wynn_knower"]["level_label"])
                k_end0 = _short_knower(runs[0]["evals"][CKPT_STEPS[-1]]["E_GiveN"][wynn_mode]["wynn_knower"]["level_label"])
                k_end1 = _short_knower(runs[1]["evals"][CKPT_STEPS[-1]]["E_GiveN"][wynn_mode]["wynn_knower"]["level_label"])
                s_tag = k_start0 if k_start0 == k_start1 else f"{k_start0}/{k_start1}"
                e_tag = k_end0 if k_end0 == k_end1 else f"{k_end0}/{k_end1}"
                if wynn_mode == "bayes_centered":
                    y_end = float(mean_v[-1]) + (-0.055 if arm_key == "scr-stage0" else 0.028)
                    ax.text(xs[-1], y_end, f"{s_tag}→{e_tag}", fontsize=6.8, color=color, fontweight="bold",
                            ha="right", va="bottom")
                else:
                    y_end = float(mean_v[-1]) + (-0.060 if arm_key == "scr-stage0" else 0.028)
                    ax.text(xs[-1], y_end, f"{s_tag}→{e_tag}", fontsize=6.8, color=color, fontweight="bold",
                            ha="right", va="bottom")

        ax.set_xticks(xs)
        ax.set_xticklabels([f"{x}k" for x in xs], fontsize=7.5)
        ax.set_ylim(-0.02, 1.05)
        ax.grid(True, linestyle=":", alpha=0.45)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_title(stitle, fontsize=9.2, fontweight="semibold", pad=5)
        if idx > 0:
            plt.setp(ax.get_yticklabels(), visible=False)
        else:
            ax.set_yticks(np.linspace(0.0, 1.0, 6))
            ax.set_yticklabels([f"{int(v*100)}%" for v in np.linspace(0.0, 1.0, 6)], fontsize=8.5)
    axes[1].set_xlabel("Training Step", fontsize=9.5)
    fig.text(0.28, 0.455, "C. Developmental Progression (5k → 35k Steps; Labels: 5k→35k Wynn Knower Stage)",
             ha="center", va="bottom", fontsize=11, fontweight="bold")


def _plot_panel_d(ax, data: dict) -> None:
    chance_vals = []
    for arm_key, label, color in ARMS:
        runs = data[arm_key]["runs"]
        steps = sorted(runs[0]["probes"].keys())
        xs = [s // 1000 for s in steps]
        v0 = np.array([runs[0]["probes"][s]["n0@start"] for s in steps])
        v1 = np.array([runs[1]["probes"][s]["n0@start"] for s in steps])
        for r in runs:
            for s in steps:
                if "chance_n0" in r["probes"][s]:
                    chance_vals.append(float(r["probes"][s]["chance_n0"]))
        mean_v = 0.5 * (v0 + v1)
        ax.fill_between(xs, np.minimum(v0, v1), np.maximum(v0, v1), color=color, alpha=0.14)
        short_name = label.replace("\n", " ")
        ax.plot(xs, mean_v, color=color, marker="o", markersize=4.2, linewidth=2.1, label=short_name)

    chance = float(np.mean(chance_vals))
    ax.axhline(chance, color="#475569", linestyle="--", linewidth=1.3, label=f"Chance ({chance:.1f}%)")
    ax.set_xticks([0, 5, 10, 15, 20, 25, 30, 35])
    ax.set_xticklabels(["0k", "5k", "10k", "15k", "20k", "25k", "30k", "35k"], fontsize=8.5)
    ax.set_xlabel("Stage-2 Training Step", fontsize=9.5)
    ax.set_ylabel("Probe Accuracy (%)", fontsize=9.5)
    ax.set_ylim(28.0, 50.0)
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title("D. Stage-1 Object Permanence Retention (v4b n0@start Probe)", fontsize=11, fontweight="bold", pad=8)
    ax.legend(loc="upper right", fontsize=8.0, frameon=True, framealpha=0.92, ncol=2)


def make_figure(trackb_dir: Path, state_dir: Path, out_path: Path) -> None:
    data = _load_arm_data(trackb_dir, state_dir)
    fig = plt.figure(figsize=(18.0, 11.2), facecolor="white")
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.40, wspace=0.16,
                           left=0.055, right=0.98, top=0.845, bottom=0.065)

    ax_a = fig.add_subplot(gs[0, 0])
    _plot_grouped_bars(
        ax_a, data,
        [
            ("E-List\n(All 2-8)", ("E_List", "overall")),
            ("E-Count\n(Trained 1-6)", ("E_Count", "routine", "N_1_6")),
            ("E-Count\n(Unseen 7-8)", ("E_Count", "routine", "N_7_8")),
            ("No-Hint\n(1-6)", ("E_Count", "nohint", "N_1_6")),
            ("Static\n(1-6)", ("E_Count", "static", "N_1_6")),
        ],
        "A. List Recitation & Point-and-Count Extrapolation (35k Steps)",
    )
    ax_a.axhline(12.5 / 100.0, color="#64748b", linestyle=":", linewidth=1.1)
    ax_a.text(2.28, 0.140, "1/8 chance\n(12.5%)", ha="center", va="bottom", fontsize=7.3, color="#334155",
              bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.88))

    ax_b = fig.add_subplot(gs[0, 1])
    _plot_grouped_bars(
        ax_b, data,
        [
            ("Bayes Cent.\n(1-6)", ("E_GiveN", "bayes_centered", "N_1_6")),
            ("Bayes Margin\n(1-6)", ("E_GiveN", "bayes_margin", "N_1_6")),
            ("Transfer Chk\n(1-6)", ("E_GiveN", "transfer_check", "N_1_6")),
            ("Pairwise\nSize-Opposed", ("E_GiveN", "bayes_centered", "pairwise_size_opposed")),
        ],
        "B. Grounded Give-N Cardinality & Size-Opposed Parity (35k Steps)",
        parity_metrics={"Bayes Cent.\n(1-6)", "Transfer Chk\n(1-6)"},
    )
    ax_b.axhline(0.5, color="#64748b", linestyle=":", linewidth=1.0)
    ax_b.text(1.22, 0.520, "Pairwise\n50% chance", ha="center", va="bottom", fontsize=7.3, color="#334155",
              bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.88))

    # Shared figure legend at top for bars/markers
    handles, labels = ax_a.get_legend_handles_labels()
    from matplotlib.lines import Line2D
    extra_handles = [
        Line2D([0], [0], marker="o", color="#0f172a", markerfacecolor="white", linestyle="None", markersize=5, label="Seed 0 (95% CI)"),
        Line2D([0], [0], marker="s", color="#0f172a", markerfacecolor="white", linestyle="None", markersize=5, label="Seed 1 (95% CI)"),
        Line2D([0], [0], marker="^", color="#0f172a", markerfacecolor="#fde047", linestyle="None", markersize=6, label="Area-Matched Mean (Panel B)"),
        Line2D([0], [0], marker="v", color="#0f172a", markerfacecolor="#fb7185", linestyle="None", markersize=6, label="Size-Opposed Mean (Panel B)"),
    ]
    fig.legend(handles + extra_handles, labels + [h.get_label() for h in extra_handles],
               loc="upper center", bbox_to_anchor=(0.515, 0.945), ncol=4, fontsize=8.5,
               frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1")

    _plot_panel_c(fig, gs[1, 0], data)
    ax_d = fig.add_subplot(gs[1, 1])
    _plot_panel_d(ax_d, data)

    total_spent = sum(r["spent"] for arm in data.values() for r in arm["runs"])
    fig.suptitle(
        f"Phase 2 (Stage 2 stage2f): Vision-Only Counting & Give-N Across 4 Arms × 2 Seeds (35k Steps, Spend ${total_spent:.2f})",
        fontsize=13.5, fontweight="bold", y=0.985,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved {out_path} ({out_path.stat().st_size:,} bytes)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trackb", type=Path, default=Path("/mnt/data/jepamath/trackb"))
    ap.add_argument("--state", type=Path, default=Path("/mnt/data/jepamath/cloud/state"))
    ap.add_argument("--out", type=Path, default=Path("/mnt/data/jepamath/program-v2/code/docs/figures/phase2_stage2_summary.png"))
    a = ap.parse_args()
    make_figure(a.trackb, a.state, a.out)


if __name__ == "__main__":
    main()
