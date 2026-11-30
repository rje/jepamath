"""Static stocks from zero through six under matched changes to object and tray paint."""

import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from appearance.frames import view
from dense_motion.data import window
from dense_motion.evaluate import load, partition
from dense_motion.profile_transfer import matched
from instance_discovery.detect import frame_grid
from inventory_static.model import read
from learned_contributions.evaluate import draws
from motion_affinity.data import label_map
from motion_affinity.graph import group
from motion_affinity.terminal_confirm import FrozenModels
from motion_grouping.analyze import describe
from pixel_detail.transfer_sets import scene_partitions
from set_comparison.train import region_features


@torch.inference_mode()
def cache(
    root,
    c,
    latest,
    *,
    paint=False,
    independent=False,
    arms=None,
    full_frame=False,
    output=None,
):
    home = root.parent
    model = FrozenModels(home)
    units = read(home / "terminal-confirm/screen.json")["units"]
    prefix = "new" if latest else "old"
    folder_root = home / "detail-transfer/scenes"
    if paint:
        latest = True
        prefix = "confirm" if independent else "dev"
        if independent:
            folder_root = root / "held-scenes"
    for s in (0, 1):
        if arms:
            dense = {a: load(root, s, a) for a in arms}
        elif paint:
            dense = {a: load(root, s, a) for a in ("replay", "paint")}
            if independent:
                dense["thin"] = load(home / "thin-motion", s, "thin")
        elif latest:
            dense = {a: load(home / "thin-motion", s, a) for a in ("compact", "thin")}
        else:
            dense = {"supp": load(home / "dense-motion", s, "supp")}
        for shape in ("box", "cylinder"):
            folder = folder_root / shape / f"cell-{c}"
            data = {}
            for r in read(folder / "manifest.json")["rows"]:
                with np.load(folder / f"{r['seed']}.npz") as z:
                    ims = z["frames"].reshape(-1, 128, 128, 3)
                    ref = z["reference"]
                    target = [
                        ref[p, n * (n - 1) // 2 : n * (n + 1) // 2]
                        for p in range(4)
                        for n in range(7)
                    ]
                    sets = {}
                    keep = np.ones((128, 128), bool) if full_frame else window(z)
                    info = (
                        dict(box=np.ones((16, 16), bool), hopper=~keep, ring=keep)
                        if full_frame
                        else z
                    )
                    if latest:
                        grid = frame_grid(view(ims, "gray"), info, model.nets[s][0])
                    else:
                        grid, regs = scene_partitions(
                            ims, z, model.nets[s], model.det[s]
                        )
                        sets["prior"] = [
                            group(
                                im, label_map(m), {"visual": model.gates[s]["visual"]}
                            )["visual"]
                            for im, m in zip(ims, regs, strict=True)
                        ]
                        sets["verified"] = target
                    for arm, h in dense.items():
                        sets[arm] = [
                            partition(v, keep)[0]
                            for v in h(torch.from_numpy(ims)).numpy()
                        ]
                    for arm, ms in sets.items():
                        vec = region_features(grid, ms)
                        x = pad_sequence(vec, batch_first=True)
                        valid = (
                            torch.arange(x.shape[1])
                            < torch.tensor([len(v) for v in vec])[:, None]
                        )
                        vals = (
                            model.heads[s](x, valid)[:, 0].double().numpy()
                            / units[str(s)]
                        )
                        counts = np.array([len(m) for m in ms])
                        complete = []
                        for m, t in zip(ms, target, strict=True):
                            complete.append(
                                len(m) == len(t) and (not len(t) or matched(m, t).all())
                            )
                        for name, d in (
                            ("scalar", vals),
                            ("complete", complete),
                            ("counts", counts),
                        ):
                            data.setdefault(arm + "_" + name, []).append(
                                np.reshape(d, (4, 7))
                            )
            np.savez_compressed(
                root / f"{output or prefix}-{s}-{shape}-{c}.npz", **data
            )


def run(root):
    rd = draws(4, 32, 370009)
    result = {}
    eligible = {}
    for s in (0, 1):
        for shape in ("box", "cylinder"):
            data = {}
            for prefix in ("old", "new"):
                for c in range(4):
                    with np.load(root / f"{prefix}-{s}-{shape}-{c}.npz") as z:
                        for k, v in z.items():
                            data.setdefault(k, []).append(v)
            data = {k: np.concatenate(v) for k, v in data.items()}
            result[f"{s}_{shape}"] = cell = {}
            for arm in ("prior", "supp", "compact", "thin", "verified"):
                masks = data[arm + "_complete"].astype(float)
                counts = data[arm + "_counts"]
                scalar = data[arm + "_scalar"]
                cell[arm] = summary = {}
                for k, values in (
                    ("complete", masks),
                    ("tally", counts == np.arange(7)),
                    ("quantity", abs(scalar - np.arange(7)) < 0.5),
                ):
                    cols = summary[k] = {}
                    occupied = values[:, :, 1:].mean(2)
                    for p, paint in enumerate(("original", "object", "tray", "both")):
                        delta = describe(occupied[:, p] - occupied[:, 0], rd)
                        cols[paint] = dict(
                            occupied=describe(occupied[:, p], rd),
                            all_seven=describe(values[:, p].all(1), rd),
                            per_stock=values[:, p].mean(0).tolist(),
                            change=delta,
                        )
                        if arm == "thin" and k in ("complete", "quantity") and p:
                            eligible.setdefault((k, paint), []).append(
                                delta[0] <= -0.10 and delta[2] < 0
                            )
    qualified = [list(t) for t, v in eligible.items() if len(v) == 4 and all(v)]
    (root / "summary.json").write_text(
        json.dumps(dict(systems=result, qualifies=qualified), indent=2) + "\n"
    )
    print("qualified", qualified, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--cell", type=int)
    p.add_argument("--latest", action="store_true")
    a = p.parse_args()
    if a.cell is None:
        run(a.root)
    else:
        cache(a.root, a.cell, a.latest)
