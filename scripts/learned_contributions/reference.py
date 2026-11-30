"""Cache verified region features and image-based object correspondences for archived edits."""

import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from appearance.frames import view
from instance_discovery.detect import frame_grid
from palette_transfer.components import masks
from pixel_detail.completion_data import load_detectors
from pixel_detail.transfer_sets import files
from set_comparison.train import region_features


def correspondence(base, edited):
    overlaps = np.count_nonzero(base[:, None] & edited[None], axis=(2, 3))
    row, col = linear_sum_assignment(overlaps, maximize=True)
    assert np.array_equal(row, np.arange(5))
    if (
        not np.all(overlaps[row, col] > 0)
        or not np.all((overlaps > 0).sum(1) == 1)
        or not np.all((overlaps > 0).sum(0) <= 1)
    ):
        raise ValueError("Ambiguous resident overlap")
    return col


@torch.inference_mode()
def run(root, cell):
    home = root.parent
    paths = [path for c, path, _ in files(home, "edit") if c == cell]
    enc = [load_detectors(home, s)[0] for s in (0, 1)]
    ids = []
    lengths = []
    features = [[], []]
    matches = []
    grown = []
    new = []
    for path in paths:
        with np.load(path) as z:
            imgs = np.concatenate(
                [z[k].reshape(-1, 128, 128, 3) for k in ("query", "bank")]
            )
            keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
            regions = [
                masks(f, False)
                for f in (
                    (np.abs(imgs.astype(np.int16) - z["empty"]).max(-1) > 10) & keep
                )
            ]
            n = [len(r) for r in regions]
            assert n == [5, 5, 6] * 2 + [5, 6] * 5
            lengths.append(n)
            ids.append(int(path.stem))
            all_match = []
            large = []
            added = []
            for k in (0, 3):
                b, g, a = regions[k : k + 3]
                mg, ma = correspondence(b, g), correspondence(b, a)
                change = np.count_nonzero(b != g[mg], axis=(1, 2))
                assert change.max() > 0 and (change == change.max()).sum() == 1
                big = int(change.argmax())
                assert g[mg[big]].sum() > b[big].sum()
                all_match.append([mg, ma])
                large.append(big)
                added.append(np.setdiff1d(np.arange(6), ma).item())
            matches.append(all_match)
            grown.append(large)
            new.append(added)
            for s in (0, 1):
                grid = frame_grid(view(imgs, "gray"), z, enc[s])
                features[s].append(torch.cat(region_features(grid, regions)).numpy())
    dest = root / "edit"
    dest.mkdir(parents=True, exist_ok=True)
    for s in (0, 1):
        np.savez_compressed(
            dest / f"{s}-{cell}.npz",
            ids=ids,
            lengths=lengths,
            features=np.concatenate(features[s]),
        )
    np.savez_compressed(
        root / f"links-{cell}.npz", ids=ids, matches=matches, grown=grown, new=new
    )
    print(cell, len(ids), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("cell", type=int)
    run(**vars(p.parse_args()))
