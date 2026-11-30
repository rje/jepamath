"""Audit the effect of wrong and absent links in a frozen visual affinity graph."""

import argparse, json
from pathlib import Path
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from appearance.frames import view
from instance_discovery.detect import frame_grid, match
from inventory_static.model import read
from learned_contributions.model import Contributions
from learned_contributions.evaluate import draws
from metric_geometry.score import squared_margin
from motion_affinity.data import label_map
from motion_affinity.features import edge_inputs
from motion_affinity.graph import components
from motion_affinity.model import Affinity
from motion_affinity.score import collect, pictures
from motion_grouping.analyze import describe
from palette_transfer.components import masks
from pixel_detail.completion_data import load_detectors
from pixel_detail.completion_eval import load_head
from pixel_detail.transfer_sets import scene_partitions
from quantity_material.analyze import outcomes
from set_comparison.train import region_features


@torch.inference_mode()
def interventions(im, pred, truth, net):
    items = list(edge_inputs(im, pred, truth))
    coords = [i[0] for i in items]
    x = torch.from_numpy(np.concatenate([i[1] for i in items]))
    category = np.concatenate([i[2] for i in items])
    correct = category == 0
    selected = (net(x) >= 0).numpy()
    src = np.concatenate([a * pred.shape[1] + b for a, b, c, d in coords])
    dst = np.concatenate([c * pred.shape[1] + d for a, b, c, d in coords])
    keys = dict(
        visual=selected,
        cut_false=selected & correct,
        restore_true=selected | correct,
        perfect=correct,
        cut_cross_object=selected & (category != 1),
        cut_background=selected & (category != 2),
    )
    same_source = x[:, 27].numpy() > 0
    scores = np.array(
        [
            [
                [
                    np.sum((category == k) & (same_source == link)),
                    np.sum((category == k) & (same_source == link) & selected),
                ]
                for k in range(3)
            ]
            for link in (False, True)
        ]
    )
    parts = {k: components(pred, src[v], dst[v]) for k, v in keys.items()}
    return parts, scores


@torch.inference_mode()
def cache(root, cell):
    home = root.parent
    study = home / "motion-affinity"
    nets = [load_detectors(home, s) for s in (0, 1)]
    det = [load_head(home / "mask-completion/results", s, "appearance") for s in (0, 1)]
    gates = []
    heads = []
    for s in (0, 1):
        h = Affinity()
        h.load_state_dict(
            torch.load(
                study / "results" / f"visual-{s}.pt",
                map_location="cpu",
                weights_only=True,
            )
        )
        gates.append(h)
        h = Contributions("linear1")
        h.load_state_dict(
            torch.load(
                home / "grounded-fit/results" / f"linear1-supported-{s}.pt",
                map_location="cpu",
                weights_only=True,
            )
        )
        heads.append(h)
    ids = []
    stats = {}
    features = {}
    edge = []
    for sid, own, ims, z in pictures(home, cell, "edit"):
        ids.append(sid)
        g, regs = scene_partitions(ims, z, nets[own], det[own])
        alt = frame_grid(view(ims, "gray"), z, nets[1 - own][0])
        keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
        truth = [
            masks(v, False)
            for v in ((np.abs(ims.astype(np.int16) - z["empty"]).max(-1) > 10) & keep)
        ]
        paired = [
            interventions(im, label_map(p), label_map(t), gates[own])
            for im, p, t in zip(ims, regs, truth, strict=True)
        ]
        edge.append([e for _, e in paired])
        parts = [p for p, _ in paired]
        for arm in parts[0]:
            ms = [p[arm] for p in parts]
            stats.setdefault(arm, []).append(
                [
                    int(len(m) == len(t) and match(m, t) == len(t))
                    for m, t in zip(ms, truth, strict=True)
                ]
            )
            for s, grid in ((own, g), (1 - own, alt)):
                vec = region_features(grid, ms)
                x = pad_sequence(vec, batch_first=True)
                v = (
                    torch.arange(x.shape[1])
                    < torch.tensor([len(y) for y in vec])[:, None]
                )
                features.setdefault(f"{s}_{arm}", []).append(
                    heads[s](x, v).double().numpy()
                )
    np.savez_compressed(
        root / f"edit-{cell}.npz", ids=ids, edge=edge, **stats, **features
    )


def run(root):
    a = collect(root, "edit")
    previous = collect(root.parent / "motion-affinity/scored", "edit")
    assert np.array_equal(a["ids"], previous["ids"]) and np.array_equal(
        a["visual"], previous["visual"]
    )
    rd = draws(4, 16, 302761)
    stat = lambda x: describe(x.reshape(64, -1).mean(1), rd)
    split_edge = a["edge"].reshape(-1, 2, 3, 2)
    edge = split_edge.sum(1)
    total = edge.sum(0)
    q = {}
    choices = {}
    for s in (0, 1):
        results = q[s] = {}
        for arm in (
            "visual",
            "cut_false",
            "restore_true",
            "perfect",
            "cut_cross_object",
            "cut_background",
        ):
            e = torch.from_numpy(a[f"{s}_{arm}"])
            if arm == "visual":
                torch.testing.assert_close(
                    e, torch.from_numpy(previous[f"{s}_visual"]), atol=2e-6, rtol=1e-5
                )
            m = squared_margin(
                e[:, :6].reshape(128, 2, 3, 1),
                e[np.arange(128) ^ 1, 6:].reshape(128, 5, 2, 1),
            ).numpy()
            scores = outcomes(m)
            choices[f"{s}_{arm}"] = m
            if arm == "visual":
                base = scores
            results[arm] = dict(
                complete=stat(a[arm]),
                both=stat(scores["both"]),
                gain=stat(scores["both"] - base["both"]),
                enlarged_five=stat(scores["enlarged_five"]),
                added_six=stat(scores["added_six"]),
            )
    out = dict(
        systems=q,
        links=total.tolist(),
        links_by_source_membership=split_edge.sum(0).tolist(),
        scenes_with_rejected_true=int((edge[:, 0, 0] != edge[:, 0, 1]).sum()),
        scenes_with_cross_object=int((edge[:, 1, 1] > 0).sum()),
        scenes_with_background=int((edge[:, 2, 1] > 0).sum()),
        images=len(edge),
    )
    (root / "summary.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )
    np.savez_compressed(root / "choices.npz", ids=a["ids"], **choices)
    print([[round(v["both"][0], 3) for v in q[s].values()] for s in (0, 1)], total)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--cell", type=int)
    a = p.parse_args()
    if a.cell is None:
        run(a.root)
    else:
        cache(a.root, a.cell)
