"""Test edge discrimination on independent motion-labeled movies, preserving natural proposals."""

import argparse, json
from pathlib import Path

import numpy as np
import torch
from inventory_static.model import read
from motion_affinity.data import label_map
from motion_affinity.features import bisect, edge_inputs
from motion_affinity.model import Affinity
from motion_grouping.render import motion_target
from pixel_detail.completion_data import load_detectors
from pixel_detail.completion_eval import load_head
from pixel_detail.transfer_sets import scene_partitions


@torch.inference_mode()
def run(study, cell):
    home = study.parent
    nets = [load_detectors(home, s) for s in (0, 1)]
    d = [load_head(home / "mask-completion/results", s, "appearance") for s in (0, 1)]
    models = [{}, {}]
    for s in (0, 1):
        for a in ("structure", "visual", "shuffled"):
            h = Affinity()
            h.load_state_dict(
                torch.load(
                    study / "results" / f"{a}-{s}.pt",
                    weights_only=True,
                    map_location="cpu",
                )
            )
            models[s][a] = h
    records = []
    for r in read(study / "held" / f"{cell}.json"):
        sid = r["seed"]
        k = r["style"]
        folder = home / "grouping/dev" if k == "rect" else home / "gap-lesson/pilot" / k
        with np.load(folder / f"cell-{cell}" / f"{sid}.npz") as z:
            clips = z["clips"]
            im = clips[0, 0]
            gt = label_map(np.stack([motion_target(f) for f in clips]))
            systems = []
            for s in (0, 1):
                _, (p,) = scene_partitions(im[None], z, nets[s], d[s])
                pred = label_map(p)
                out = {}
                for style, pm in [("natural", pred), ("bisected", bisect(pred))]:
                    items = list(edge_inputs(im, pm, gt))
                    x = torch.from_numpy(np.concatenate([i[1] for i in items]))
                    cat = np.concatenate([i[2] for i in items])
                    mask = x[:, 27].numpy() > 0
                    for a, h in models[s].items():
                        select = (h(x, a == "structure") >= 0).numpy()
                        out[f"{a}_{style}"] = [
                            (int(c.sum()), int((c & select).sum()))
                            for c in (cat == 0, cat == 1, cat == 2, (cat == 0) & ~mask)
                        ]
                systems.append(out)
        records.append(dict(seed=sid, style=k, systems=systems))
    (study / f"held-score-{cell}.json").write_text(json.dumps(records) + "\n")


def summary(study):
    rec = [r for c in range(4) for r in read(study / f"held-score-{c}.json")]
    res = []
    for s in (0, 1):
        out = {}
        for k in rec[0]["systems"][s]:
            counts = np.sum([r["systems"][s][k] for r in rec], axis=0)
            out[k] = dict(
                counts=counts.tolist(),
                accepted=[float(b / a) if a else None for a, b in counts],
            )
        res.append(out)
    (study / "held-link-results.json").write_text(
        json.dumps(dict(parents=len({r["seed"] for r in rec}), systems=res), indent=2)
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("study", type=Path)
    p.add_argument("--cell", type=int)
    a = p.parse_args()
    if a.cell is None:
        summary(a.study)
    else:
        run(a.study, a.cell)
