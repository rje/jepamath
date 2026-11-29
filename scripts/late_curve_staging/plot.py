"""Plot layout-bootstrap uncertainty in balanced choices at each retained training checkpoint."""

import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def plot(root):
    r = json.loads((root / "learning-curve.json").read_text())
    fig, axes = plt.subplots(
        2, 2, figsize=(8, 6), sharex=True, sharey=True, layout="constrained"
    )
    for ax, (stage, arm) in zip(
        axes.flat,
        ((s, p) for s in ("opaque", "open") for p in ("plain0", "plain1")),
        strict=True,
    ):
        b = r["stages"][stage][arm]["estimates"]
        for method, color, label, style in [
            ("intact", "#006b69", "Matched futures", "-"),
            ("permuted", "#ad4b16", "Shuffled opaque futures", "--"),
        ]:
            keys = ["starting", *(f"{method}-{k}" for k in (5000, 30000, 100000))]
            vals = np.asarray([b[key]["late"]["balanced_presence"] for key in keys])
            x = np.arange(4)
            ax.plot(
                x,
                vals[:, 0],
                linestyle=style,
                marker="o",
                color=color,
                label=label,
                markersize=4,
            )
            ax.fill_between(x, vals[:, 1], vals[:, 2], color=color, alpha=0.12, lw=0)
        ax.set_title(
            f"{stage.capitalize()} · parent {arm[-1]}",
            loc="left",
            fontsize=11,
            fontweight="semibold",
        )
        ax.grid(axis="y", color="#dfdfdf", lw=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.axhline(0.5, color="#777", lw=0.8, linestyle=":")
        ax.set_xticks(range(4), ["Start", "5k", "30k", "100k"])
        ax.set_ylim(0.24, 1.04)
        ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2, frameon=False)
    fig.supylabel("Late balanced accuracy")
    fig.suptitle(
        "Direct-experience learning on the retired 80M panel",
        fontsize=14,
        fontweight="semibold",
    )
    fig.savefig(root / "learning-curve.png", dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", type=Path)
    plot(p.parse_args().study)
