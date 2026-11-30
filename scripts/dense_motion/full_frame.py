"""Ablate the supplied tray region using identical single-image detector activations."""

import argparse, json
from pathlib import Path
import numpy as np
import torch
from dense_motion.data import window
from dense_motion.evaluate import load, partition
from dense_motion.profile_transfer import matched
from inventory_static.model import read
from learned_contributions.evaluate import draws
from motion_grouping.analyze import describe


@torch.inference_mode()
def cache(root, c):
    home = root.parent
    for s in (0, 1):
        net = load(home / "paint-diversity", s, "paint")
        for shape in ("box", "cylinder"):
            folder = home / "detail-transfer/scenes" / shape / f"cell-{c}"
            rows = []
            for r in read(folder / "manifest.json")["rows"]:
                with np.load(folder / f"{r['seed']}.npz") as z:
                    reg = window(z)
                    ims = z["frames"].reshape(-1, 128, 128, 3)
                    refs = z["reference"]
                    raw = net(torch.from_numpy(ims)).numpy()
                    stats = []
                    for j, p in enumerate(raw):
                        palette, n = divmod(j, 7)
                        t = refs[palette, n * (n - 1) // 2 : n * (n + 1) // 2]
                        assert not np.any(t & ~reg)
                        arms = []
                        for mask in (reg, np.ones_like(reg)):
                            pieces = partition(p, mask)[0]
                            hit = matched(pieces, t).sum() if n else 0
                            outside = ~np.any(pieces & reg, (1, 2))
                            across = np.any(pieces & ~reg, (1, 2)) & ~outside
                            arms.append(
                                [
                                    len(pieces) == n and hit == n,
                                    len(pieces) == n,
                                    len(pieces),
                                    hit,
                                    outside.sum(),
                                    across.sum(),
                                ]
                            )
                        stats.append(arms)
                    rows.append(np.reshape(stats, (4, 7, 2, 6)))
            np.save(root / f"{s}-{shape}-{c}.npy", rows)


def run(root):
    home = root.parent
    rd = draws(4, 32, 374091)
    out = {}
    important = []
    for s in (0, 1):
        for shape in ("box", "cylinder"):
            x = np.concatenate(
                [np.load(root / f"{s}-{shape}-{c}.npy") for c in range(4)]
            )
            check = []
            for c in range(4):
                with np.load(
                    home / "paint-diversity" / f"dev-{s}-{shape}-{c}.npz"
                ) as z:
                    check.append(z["paint_complete"])
            assert np.array_equal(np.concatenate(check), x[:, :, :, 0, 0])
            result = out[f"{s}_{shape}"] = {}
            for j, k in enumerate(("original", "object", "tray", "both")):
                cells = x[:, j]
                orig, full = cells[:, 1:, :, 0].mean(1).T
                delta = describe(full - orig, rd)
                result[k] = dict(
                    window=describe(orig, rd),
                    full=describe(full, rd),
                    change=delta,
                    full_tally=describe(cells[:, 1:, 1, 1].mean(1), rd),
                    blank_full=describe(cells[:, 0, 1, 0], rd),
                    blank_window=describe(cells[:, 0, 0, 0], rd),
                    outside_mean=float(cells[:, :, 1, 4].mean()),
                    crossing_mean=float(cells[:, :, 1, 5].mean()),
                )
                if j == 0:
                    important.append(delta[0] <= -0.10 and delta[2] < 0)
    (root / "summary.json").write_text(
        json.dumps(dict(systems=out, important=all(important)), indent=2) + "\n"
    )
    print(all(important), [(k, v["original"]["full"][0]) for k, v in out.items()])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--cell", type=int)
    a = p.parse_args()
    if a.cell is None:
        run(a.root)
    else:
        cache(a.root, a.cell)
