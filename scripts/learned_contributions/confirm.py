"""Independent five/six conservation test for a prospectively qualified scalar comparator."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from appearance.frames import view
from cross_movie.lesson import net_from, raw
from instance_discovery.detect import frame_grid
from inventory_static.model import read, sha
from learned_contributions.evaluate import draws
from learned_contributions.model import Contributions
from metric_geometry.score import squared_margin
from motion_grouping.analyze import describe
from paired_emptying.confirm import prepare_images
from pixel_detail.completion_data import load_detectors
from pixel_detail.completion_eval import load_head
from pixel_detail.transfer_sets import scene_partitions
from quantity_material.analyze import outcomes
from set_comparison.train import region_features


@torch.inference_mode()
def run(study):
    streams = {"learned-contributions": 334, "grounded-fit": 342}
    first = streams[study.name]
    if read(study / "summary.json")["confirm"] is not True:
        raise ValueError("Archive qualification required")
    root = study / "confirmation"
    prepare_images(root, first)
    home = study.parent
    rows = sorted(read(root / "inputs/rows.json"))
    ids = [r[3] for r in rows]
    assert len(set(ids)) == 128 and all(first <= i // 1000000 < first + 8 for i in ids)
    assert all(
        rows[i][:2] == rows[i ^ 1][:2] and rows[i][2] != rows[i ^ 1][2]
        for i in range(128)
    )
    nets = [load_detectors(home, s) for s in (0, 1)]
    det = [load_head(home / "mask-completion/results", s, "appearance") for s in (0, 1)]
    lock = read(root / "lock.json")
    features = [[], []]
    for cell, rank, _, sid in rows:
        owner = (cell + rank) % 2
        path = root / "inputs" / f"{sid}.npz"
        assert sha(path) == lock[path.name]
        with np.load(path) as z:
            imgs = np.concatenate(
                [z[k].reshape(-1, 128, 128, 3) for k in ("query", "bank")]
            )
            grid, regions = scene_partitions(imgs, z, nets[owner], det[owner])
            alt = frame_grid(view(imgs, "gray"), z, nets[1 - owner][0])
            features[owner].extend(region_features(grid, regions))
            features[1 - owner].extend(region_features(alt, regions))
    grounded = study.name == "grounded-fit"
    arms = {
        "primary": ("linear1", "supported" if grounded else "paired"),
        "shuffled": ("linear1", "shuffled"),
        "control": ("linear1", "raw") if grounded else ("nonlinear32", "paired"),
    }
    res, choices = {}, {}
    rd = draws(4, 16, first * 1000 + 1)
    stat = lambda a: describe(a.reshape(64, -1).mean(1), rd)
    for s, vecs in enumerate(features):
        x = pad_sequence(vecs, batch_first=True)
        v = torch.arange(x.shape[1]) < torch.tensor([len(f) for f in vecs])[:, None]
        baseline = net_from(
            home / "visible-reservoir/results" / f"plain{s}-side.pt", "cpu"
        )
        emb = {"frozen": raw(baseline, x, v), "tally": v.sum(1, keepdim=True)}
        for k, (mode, arm) in arms.items():
            net = Contributions(mode)
            net.load_state_dict(
                torch.load(
                    study / "results" / f"{mode}-{arm}-{s}.pt",
                    map_location="cpu",
                    weights_only=True,
                )
            )
            emb[k] = net(x, v)
        scores = {}
        for k, t in emb.items():
            e = t.reshape(128, 16, -1).double()
            m = squared_margin(
                e[:, :6].reshape(128, 2, 3, -1),
                e[np.arange(128) ^ 1, 6:].reshape(128, 5, 2, -1),
            ).numpy()
            scores[k] = outcomes(m)
            choices[f"{s}_{k}"] = m
        metrics = ("both", "enlarged_five", "added_six")
        rates = {k: {j: stat(sc[j]) for j in metrics} for k, sc in scores.items()}
        effects = {
            k: {j: stat(scores["primary"][j] - scores[k][j]) for j in metrics}
            for k in ("frozen", "shuffled", "control")
        }
        by = [{j: stat(scores["primary"][j][:, i]) for j in metrics} for i in (0, 1)]
        relative = all(
            sc["both"][0] >= 0.05 and sc["both"][1] > 0 for sc in effects.values()
        ) and all(effects["frozen"][j][1] > -0.05 for j in metrics[1:])
        res[s] = dict(
            rates=rates,
            effects=effects,
            construction=by,
            relative=relative,
            absolute=all(t[1] > 0.75 for sc in by for t in sc.values()),
        )
    (root / "summary.json").write_text(
        json.dumps(res, indent=2, allow_nan=False) + "\n"
    )
    np.savez_compressed(root / "choices.npz", ids=ids, **choices)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("study", type=Path)
    run(**vars(p.parse_args()))
