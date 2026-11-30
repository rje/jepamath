"""Evaluate paired query-geometry changes against independent fixed or matched references."""

import argparse, json
from pathlib import Path
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from appearance.frames import view
from cylinder_spacing.score import patch_encoder
from instance_discovery.detect import Detector
from inventory_static.model import read, sha
from metric_geometry.score import vectors
from motion_grouping.analyze import describe
from palette_transfer.components import masks
from set_comparison.train import Comparator, frame_grid, region_features
from visible_reservoir.crossed_sources import scores
from visible_reservoir.geometry_render import SHAPES, HEIGHTS


def summarize(conditions, pairs, draws):
    rates = {}
    for k, by in conditions.items():
        block = []
        for a, b in pairs:
            direct = [[], []]
            for q, donor in ((a, b), (b, a)):
                for j, ref in enumerate((conditions["cylinder_44"], by)):
                    direct[j].append(scores(by[q], ref[donor]))
            block.append(np.mean(direct, axis=1))
        rates[k] = np.asarray(block)
    result = {}
    baseline = rates["cylinder_44"]
    for k, a in rates.items():
        result[k] = {}
        for j, kind in enumerate(("fixed", "matched")):
            result[k][kind] = {
                name: describe(a[:, j, t], draws)
                for t, name in enumerate(("five", "six", "single", "both"))
            }
            result[k][kind]["joint_change"] = describe(
                a[:, j, 3] - baseline[:, j, 3], draws
            )
    return result


@torch.inference_mode()
def run(panel, study, weights):
    sources = []
    pairs = []
    orientations = []
    for cell in range(4):
        folder = panel / f"cell-{cell}"
        rows = read(folder / "manifest.json")["rows"]
        n = len(rows)
        assert n in (8, 16) and (not cell or len(sources) == n * cell)
        pairs.extend(
            (n * cell + np.random.default_rng([2407, cell, n]).permutation(n)).reshape(
                -1, 2
            )
        )
        sources.extend(folder / f"{r['seed']}.npz" for r in rows)
        orientations.extend([6 - np.array(r["side_order"]) for r in rows])
    rng = np.random.default_rng(290799)
    draws = np.concatenate(
        [rng.integers(c * n // 2, (c + 1) * n // 2, (10000, n // 2)) for c in range(4)],
        axis=1,
    )
    order = np.argsort(np.asarray(orientations).reshape(-1, 2, 2), axis=-1)
    lock = read(Path("scripts/visible_reservoir/lock.json"))
    systems = {}
    for s in (0, 1):
        enc = patch_encoder(weights, s, lock, "cpu")
        det = Detector().eval()
        f = weights / f"plain{s}-wide.pt"
        assert sha(f) == lock[f.name]
        det.load_state_dict(
            torch.load(f, map_location="cpu", weights_only=True)["detector"]
        )
        head = Comparator("sum").eval()
        f = study / "results" / f"plain{s}-side.pt"
        assert sha(f) == read(study / "results/weights.json")[f.name]
        head.load_state_dict(torch.load(f, map_location="cpu", weights_only=True))
        banks = {m: {} for m in ("detected", "verified", "tally")}
        for path, truth in zip(sources, orientations, strict=True):
            with np.load(path) as z:
                frames = z["frames"].reshape(24, 128, 128, 3).copy()
                frames[:, z["hopper"]] = np.median(
                    z["empty"][z["ring"]], axis=0
                ).astype(np.uint8)
                grid = frame_grid(view(frames, "gray"), z, enc)
                keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
                observed = (det(grid).sigmoid()[:, 0].numpy() >= 0.5) & keep
                verified = (
                    abs(frames.astype(np.int16) - z["empty"]).max(-1) > 10
                ) & keep
                for m, fg in (("detected", observed), ("verified", verified)):
                    feat = region_features(
                        grid, (masks(p, m == "detected") for p in fg)
                    )
                    counts = torch.tensor([len(v) for v in feat])
                    if m == "verified":
                        assert np.array_equal(
                            counts.reshape(6, 4).numpy(), np.tile(truth, (6, 1))
                        )
                    x = pad_sequence(feat, batch_first=True)
                    good = torch.arange(x.shape[1]) < counts[:, None]
                    embedding = vectors(head, (x, good)).numpy().reshape(6, 4, -1)
                    for i, (shape, height) in enumerate(
                        (sh, h) for sh in SHAPES for h in HEIGHTS
                    ):
                        k = f"{shape}_{round(height*1000)}"
                        banks[m].setdefault(k, []).append(embedding[i])
                        if m == "detected":
                            banks["tally"].setdefault(k, []).append(
                                counts.reshape(6, 4, 1)[i].double().numpy()
                            )
        for m, conditions in banks.items():
            aligned = {
                k: np.take_along_axis(
                    np.asarray(v).reshape(len(v), 2, 2, -1), order[..., None], axis=2
                )
                for k, v in conditions.items()
            }
            systems[f"{s}_{m}"] = summarize(aligned, pairs, draws)
        print(
            s,
            {
                k: v["fixed"]["joint_change"]
                for k, v in systems[f"{s}_detected"].items()
            },
            flush=True,
        )
    (panel / "scores.json").write_text(
        json.dumps(
            dict(
                systems=systems,
                pairs=[[sources[a].stem, sources[b].stem] for a, b in pairs],
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("panel", "study", "weights"):
        p.add_argument(key, type=Path)
    run(**vars(p.parse_args()))
