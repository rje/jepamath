"""Trace paired lower-stock decisions against an unchanged upper stock and reference bank."""

import argparse, json
from pathlib import Path
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from inventory_static.model import read
from cross_movie.lesson import net_from
from metric_geometry.score import vectors
from pixel_detail.completion_data import load_detectors
from pixel_detail.completion_eval import load_head
from pixel_detail.transfer_sets import scene_partitions
from set_comparison.train import region_features

NAMES = (
    "independent",
    "small_removed",
    "small_compensated",
    "middle_removed",
    "middle_compensated",
)


@torch.inference_mode()
def collect(root, s, cell):
    home = root.parent
    folder = root / "edits" / f"cell-{cell}"
    rows = read(folder / "manifest.json")["rows"]
    nets = load_detectors(home, s)
    comp = load_head(home / "mask-completion/results", s, "appearance")
    sets = {"detector": [], "reference": []}
    tally = []
    for row in rows:
        with np.load(folder / f"{row['seed']}.npz") as z:
            grid, regs = scene_partitions(z["frames"], z, nets, comp)
            for k, parts in (("detector", regs), ("reference", z["reference"])):
                sets[k].extend(region_features(grid, parts))
            tally.append([len(p) for p in regs])
    inputs = {}
    for k, seq in sets.items():
        x = pad_sequence(seq, batch_first=True)
        v = torch.arange(x.shape[1]) < torch.tensor([len(a) for a in seq])[:, None]
        for mode in ("paired", "frozen"):
            f = (
                home / "paired-emptying/results" / f"paired-{s}.pt"
                if mode == "paired"
                else home / "visible-reservoir/results" / f"plain{s}-side.pt"
            )
            inputs[mode + "_" + k] = (
                vectors(net_from(f, "cpu"), (x, v)).numpy().reshape(len(rows), 4, 32)
            )
    inputs["tally"] = np.array(tally)[..., None]
    with np.load(home / "paired-shape-range/features" / f"{s}-{cell}.npz") as old:
        scores = {}
        for k, new in inputs.items():
            if k not in old.files and k != "tally":
                continue
            field = old["counts"][:, :, :, 0:1] if k == "tally" else old[k]
            field = field[:, :, 0]
            store = []
            for i, row in enumerate(rows):
                n = row["count"]
                rank = row["rank"]
                ix = n - 4
                donors = np.arange(6) + 6 * (rank // 6)
                donors = donors[donors != rank]
                bank = field[donors, ix - 1 : ix + 1]
                query = np.concatenate((field[rank, ix - 1 : ix + 1], new[i]), axis=0)
                distances = ((query[:, None, None] - bank[None]) ** 2).sum(-1).mean(1)
                margin = distances[:, 1] - distances[:, 0]
                # Columns are the original lower and upper followed by the four edited lowers.
                store.append(margin)
            scores[k] = store
    dest = root / "features"
    dest.mkdir(exist_ok=True)
    np.savez_compressed(
        dest / f"{s}-{cell}.npz",
        rank=[r["rank"] for r in rows],
        count=[r["count"] for r in rows],
        **scores,
    )


def summarize(root):
    rng = np.random.default_rng(330127)
    draws = np.concatenate(
        [rng.integers(i * 8, (i + 1) * 8, (10000, 8)) for i in range(4)], 1
    )
    go = lambda m: (m > 0) + 0.5 * (m == 0)
    summary = {}
    for s in (0, 1):
        cells = [np.load(root / "features" / f"{s}-{c}.npz") for c in range(4)]
        seed = {}
        for key in ("paired_detector", "paired_reference", "frozen_detector", "tally"):
            by = {}
            for n in (5, 6):
                data = np.full((32, 6, 6), np.nan)
                for c, z in enumerate(cells):
                    select = z["count"] == n
                    r = z["rank"][select]
                    data[8 * c + r // 6, r % 6] = z[key][select]
                valid = np.isfinite(data[:, :, 0])
                weights = valid.sum(1)

                # Resample blocks with their surviving stocks. All compared arms use the same exclusions.
                def stat(x):
                    block = np.where(valid, x, 0).sum(1)
                    boot = block[draws].sum(1) / weights[draws].sum(1)
                    return [
                        float(block.sum() / weights.sum()),
                        *np.quantile(boot, [0.025, 0.975]).tolist(),
                    ]

                upper = go(-data[:, :, 1])
                arms = {}
                joints = {}
                for name, col in zip(NAMES, (0, 2, 3, 4, 5), strict=True):
                    lo = go(data[:, :, col])
                    joint = upper * lo
                    joints[name] = joint
                    arms[name] = dict(
                        joint=stat(joint),
                        lower=stat(lo),
                        upper=stat(upper),
                        order=stat(go(data[:, :, col] - data[:, :, 1])),
                    )
                differences = {}
                for part in ("small", "middle"):
                    differences[part + "_removal_vs_independent"] = stat(
                        joints[part + "_removed"] - joints["independent"]
                    )
                    differences[part + "_growth_vs_removal"] = stat(
                        joints[part + "_compensated"] - joints[part + "_removed"]
                    )
                by[n] = dict(
                    layouts=int(valid.sum()), arms=arms, differences=differences
                )
            seed[key] = by
        for z in cells:
            z.close()
        summary[s] = seed
        for n, rank in seed["paired_detector"].items():
            print(
                s,
                n,
                [(a, round(v["joint"][0], 3)) for a, v in rank["arms"].items()],
                flush=True,
            )
    (root / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--seed", type=int)
    p.add_argument("--cell", type=int)
    a = p.parse_args()
    if a.seed is None:
        summarize(a.root)
    else:
        collect(a.root, a.seed, a.cell)
