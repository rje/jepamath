"""Reconcile the trace with archived native forecasts and report whole-layout uncertainty."""

import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from sequence_learning.trace import BITS, read

COUNTS = BITS.sum(1)
STAGES = (
    "initial",
    "visual1",
    "visual2",
    "visual3",
    "state1",
    "state2",
    "state3",
    "change1",
    "change2",
    "change3",
    "transfer_state2",
    "transfer_state3",
    "transfer_change2",
    "transfer_change3",
    "shuffled",
)
SEEDS = ("plain0", "plain1")
BOOT = np.random.default_rng(111).integers(256, size=(10000, 256))
BOOT_WEIGHTS = np.stack([np.bincount(row, minlength=256) for row in BOOT])


def interval(credit, weights=1):
    weights = np.broadcast_to(weights, credit.shape)
    num = (credit * weights).sum(axis=1)
    den = weights.sum(axis=1)
    if not den.sum():
        return None
    boot_den = BOOT_WEIGHTS @ den
    boot_num = BOOT_WEIGHTS @ num
    rates = boot_num[boot_den > 0] / boot_den[boot_den > 0]
    return [num.sum() / den.sum(), *np.quantile(rates, [0.025, 0.975])]


def max_credit(values):
    tie = abs(values - values.max(-1, keepdims=True)) <= 1e-12
    return tie / tie.sum(-1, keepdims=True)


def analyze(path, original, parent):
    train = read(original / "payload/manifest.json")["fit"]
    test = read(original / "heldout/manifest.json")["rows"]
    with np.load(path) as z:
        if z["seeds"].tolist() != [r["seed"] for r in test] or z[
            "train_seeds"
        ].tolist() != [r["seed"] for r in train]:
            raise ValueError("Layouts or ordering changed")
        archive = []
        for s in range(0, 256, 16):
            rows = read(original / "results" / f"{parent}-{s:03}.json")["rows"]
            assert [r["seed"] for r in rows] == z["seeds"][s : s + 16].tolist()
            archive.extend(r["true"]["late"] for r in rows)
        original_bank = max_credit(-np.array(archive))
        replay_bank = max_credit(-z["native"])
        mismatch = np.any(original_bank != replay_bank, -1)
        delta = float(abs(z["native"] - archive).max())
        if mismatch.sum() > 10 or delta > 0.002:
            raise ValueError(
                f"Replayed ending distances diverged: {mismatch.sum()} decisions, max {delta}"
            )
        native = (original_bank * (COUNTS[:, None] == COUNTS)).sum(-1)
        expected = read(original / "results" / f"{parent}-summary.json")["arms"][
            "true"
        ]["windows"]["late"]["four_way_final_count"][0]
        assert abs(native.mean() - expected) < 1e-12
        output = dict(
            replay_different_choices=int(mismatch.sum()),
            max_abs_distance_difference=delta,
            native_count=interval(native),
            stages={},
        )
        vis = z["visible_pixels"]
        output["layouts_with_pixel_difference_per_block"] = vis.sum(0).tolist()
        wrong = 1 - native
        output["native_misses"] = float(wrong.sum())
        output["native_one_delivery_misses"] = float((wrong * (COUNTS == 1)).sum())
        output["native_count_by_deliveries"] = [
            interval(native, COUNTS == k) for k in range(3)
        ]
        for key in STAGES:
            s = z[key]
            if s.shape != (256, 4, 5) or not np.isfinite(s).all():
                raise ValueError("Invalid diagnostic scores")
            bit_preds = np.where(
                s[:, :, :2] > 0.5, 1.0, np.where(s[:, :, :2] < 0.5, 0.0, 0.5)
            )
            credit = np.where(BITS == 1, bit_preds, 1 - bit_preds)
            votes = max_credit(s[:, :, 2:])
            count = votes[:, np.arange(4), COUNTS]
            stats = dict(
                bits=[interval(credit[:, :, i]) for i in range(2)],
                count=interval(count),
                bits_on_misses=[interval(credit[:, :, i], wrong) for i in range(2)],
                count_on_native_misses=interval(count, wrong),
                count_on_one_delivery_misses=interval(count, wrong * (COUNTS == 1)),
                count_by_deliveries=[interval(count, COUNTS == k) for k in range(3)],
                count_minus_native=interval(count - native),
            )
            for i, bit in enumerate((2, 1)):
                positive = np.flatnonzero(BITS[:, i])
                diff = s[:, positive, i] - s[:, positive ^ bit, i]
                stats[f"paired_rank_{i+1}"] = interval(
                    np.where(diff > 0, 1.0, np.where(diff < 0, 0.0, 0.5))
                )
            clean = ~vis[:, 1:, 0].any(1)
            stats["first_bit_without_later_pixels"] = interval(
                credit[:, :, 0], clean[:, None]
            )
            output["stages"][key] = stats
        # Check how much the decoder improves on a majority-class guess on the same error subset.
        output["always_one_on_native_misses"] = interval(
            np.broadcast_to((COUNTS == 1).astype(float), native.shape), wrong
        )
        output["later_blocks_without_first_bit_pixels"] = int(clean.sum())
        return output


def plot(pair, out):
    colors = ["#006c66", "#b14f3d"]
    fig, axes = plt.subplots(
        1, 3, figsize=(13.9, 5.3), gridspec_kw={"width_ratios": [1, 1, 1.08]}
    )

    def marks(ax, rows):
        for i, p in enumerate(SEEDS):
            v = np.asarray(rows(pair[p])) * 100
            y = np.arange(len(v)) + (i - 0.5) * 0.16
            ax.errorbar(
                v[:, 0],
                y,
                xerr=np.maximum(0, np.stack([v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]])),
                fmt="o",
                color=colors[i],
                capsize=2.5,
                ms=6,
                label=f"Seed {i}",
            )
        ax.set_xlim(-2, 103)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.grid(axis="x", alpha=0.16)
        ax.invert_yaxis()
        ax.spines[["left", "right", "top"]].set_visible(False)
        ax.tick_params(axis="y", length=0)

    for i, ax in enumerate(axes[:2]):
        stages = ["visual" + str(i + 1), "state1", "state2", "state3"]
        marks(
            ax,
            lambda p: [p["stages"][s]["bits"][i] for s in stages]
            + [p["stages"]["state3"][f"paired_rank_{i+1}"]],
        )
        ax.set_yticks(
            range(5),
            [
                "Visual block " + str(i + 1),
                "Memory 1",
                "Memory 2",
                "Memory 3",
                "Final matched pair",
            ],
        )
        ax.set_title(
            ("First", "Second")[i] + " trip loaded?", loc="left", fontweight="bold"
        )
        ax.axvline(50, color="#717171", linestyle=":", lw=1)
        ax.set_xlabel("Load decision accuracy (%)")
    marks(
        axes[2],
        lambda p: [
            p["native_count"],
            p["stages"]["state3"]["count"],
            p["stages"]["change3"]["count"],
            p["stages"]["state3"]["count_on_native_misses"],
            p["always_one_on_native_misses"],
        ],
    )
    axes[2].set_yticks(
        range(5),
        [
            "Original choice",
            "Final-state probe",
            "Final minus initial state",
            "Probe on original misses",
            "Always one on misses",
        ],
    )
    axes[2].set_title("How many deliveries?", loc="left", fontweight="bold")
    axes[2].set_xlabel("Exact count accuracy (%)")
    axes[2].legend(loc="lower right", bbox_to_anchor=(1, 1.13), ncol=2, frameon=False)
    fig.suptitle(
        "Following the loaded claw through the frozen models",
        x=0.045,
        y=0.99,
        ha="left",
        fontsize=18,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0.015, 0.15, 0.99, 0.985), w_pad=1.4)
    fig.text(
        0.045,
        0.078,
        "Matched pairs compare the loaded score in two movies that differed only on that trip. Other rows score one movie at a time.",
        fontsize=10,
    )
    fig.text(
        0.045,
        0.037,
        "Readouts were trained with labels on separate layouts. Misses are specific to each original model. Bars show 95% intervals across layouts.",
        fontsize=10,
    )
    fig.savefig(out, dpi=175, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for name in ("results", "original", "out"):
        ap.add_argument(name, type=Path)
    a = ap.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    pair = {p: analyze(a.results / f"{p}.npz", a.original, p) for p in SEEDS}
    (a.out / "trace.json").write_text(
        json.dumps(pair, indent=2, allow_nan=False) + "\n"
    )
    plot(pair, a.out / "signal-trace.png")
