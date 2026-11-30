"""Cross image-space masks independently of the receiving encoder and comparator."""

import argparse, json
from pathlib import Path
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from inventory_static.model import read, sha
from metric_geometry.score import vectors, squared_margin
from motion_grouping.analyze import describe
from pixel_detail.transfer_sets import scene_partitions
from pixel_detail.completion_eval import load_head
from pixel_detail.completion_data import load_detectors
from cross_movie.lesson import net_from
from quantity_material.analyze import outcomes
from set_comparison.train import region_features


@torch.inference_mode()
def run(root):
    home = root.parent
    data = home / "conservation-confirm/trace-input"
    rows = sorted(read(data / "rows.json"))
    ids = [r[3] for r in rows]
    assert all(
        sha(data / k) == v
        for k, v in read(Path("scripts/visible_reservoir/edit-lock.json")).items()
    )
    detectors = [load_detectors(home, s) for s in (0, 1)]
    completion = [
        load_head(home / "mask-completion/results", s, "appearance") for s in (0, 1)
    ]
    seq = {(e, m): [] for e in (0, 1) for m in (0, 1)}
    for sid in ids:
        with np.load(data / f"{sid}.npz") as z:
            ims = np.concatenate(
                [z[k].reshape(-1, 128, 128, 3) for k in ("query", "bank")]
            )
            candidates = [
                scene_partitions(ims, z, d, h)
                for d, h in zip(detectors, completion, strict=True)
            ]
            for (e, m), v in seq.items():
                v.extend(region_features(candidates[e][0], candidates[m][1]))
    stats = {}
    raw = {}
    margins = {}
    rng = np.random.default_rng(302761)
    draw = np.concatenate(
        [rng.integers(c * 16, (c + 1) * 16, (10000, 16)) for c in range(4)], 1
    )
    stat = lambda x: describe(x.reshape(64, -1).mean(1), draw)
    for (e, m), v in seq.items():
        x = pad_sequence(v, batch_first=True)
        valid = torch.arange(x.shape[1]) < torch.tensor([len(q) for q in v])[:, None]
        head = net_from(root / "results" / f"paired-{e}.pt", "cpu")
        a = vectors(head, (x, valid)).reshape(128, 16, 32)
        q = a[:, :6].reshape(128, 2, 3, 32)
        b = a[np.arange(128) ^ 1, 6:].reshape(128, 5, 2, 32)
        k = f"encoder{e}_masks{m}"
        margins[k] = squared_margin(q, b).numpy()
        if e == m:
            with np.load(root / f"edit-choices-{e}.npz") as z:
                assert np.array_equal(
                    np.array(ids).astype(str), z["ids"].astype(str)
                ) and np.array_equal(np.sign(margins[k]), np.sign(z["paired"]))
        raw[e, m] = outcomes(margins[k])
        stats[k] = {
            j: stat(raw[e, m][j])
            for j in ("both", "enlarged_five", "added_six", "order")
        }
    a, b, c, d = [raw[ix]["both"] for ix in ((0, 0), (0, 1), (1, 0), (1, 1))]
    mask_effect = 0.5 * ((a - b) + (c - d))
    receiver_effect = 0.5 * ((a - c) + (b - d))
    assert np.allclose(mask_effect + receiver_effect, a - d)
    result = dict(
        systems=stats,
        mask_effect=stat(mask_effect),
        receiver_effect=stat(receiver_effect),
        interaction=stat(a - b - c + d),
        total=stat(a - d),
        receiver_minus_mask=stat(receiver_effect - mask_effect),
    )
    (root / "seed-swap.json").write_text(json.dumps(result, indent=2) + "\n")
    np.savez_compressed(root / "seed-swap-choices.npz", ids=ids, **margins)
    print({k: v for k, v in result.items() if k != "systems"}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    run(**vars(p.parse_args()))
