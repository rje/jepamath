"""Confirm a qualified comparison head on a fresh material-matched reciprocal edit panel."""

import argparse, json, tarfile
from pathlib import Path
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from cross_movie.lesson import net_from
from inventory_static.model import read, sha
from metric_geometry.score import squared_margin, vectors
from motion_grouping.analyze import describe
from perimeter_edit.fresh import run as render
from pixel_detail.completion_data import load_detectors
from pixel_detail.completion_eval import load_head
from pixel_detail.transfer_sets import visual_sets
from quantity_material.analyze import outcomes
from quantity_material.stage import stage


def prepare_images(root, first_stream):
    home = root.parent.parent
    root.mkdir(exist_ok=True, parents=True)
    render(root, first_stream)
    stage(
        root,
        home / "quantity-lesson",
        home / "conservation-confirm/trace-input",
        True,
        root / "lock.json",
    )
    audit = read(root / "audit.json")
    assert (
        audit["layouts"] == 128
        and audit["triplets"] == audit["perimeter_matched_triplets"] == 256
    )
    dest = root / "inputs"
    dest.mkdir(exist_ok=True)
    lock = read(root / "lock.json")
    with tarfile.open(root / "bundle/scenes.tar") as tar:
        for it in tar:
            if it.name == "rows.json" or it.name.endswith(".npz"):
                assert Path(it.name).name == it.name and it.isfile()
                f = dest / it.name
                f.write_bytes(tar.extractfile(it).read())
                assert sha(f) == lock[it.name]


def prepare(root):
    assert all(v["passed"] for v in read(root.parent / "summary.json").values())
    prepare_images(root, 322)


@torch.inference_mode()
def score(root, s):
    home = root.parent.parent
    rows = sorted(read(root / "inputs/rows.json"))
    ids = [row[3] for row in rows]
    assert len(set(ids)) == 128 and all(322 <= i // 1000000 <= 329 for i in ids)
    assert all(
        rows[j][:2] == rows[j ^ 1][:2] and rows[j][2] != rows[j ^ 1][2]
        for j in range(128)
    )
    nets = load_detectors(home, s)
    head = load_head(home / "mask-completion/results", s, "appearance")
    sets = []
    lock = read(root / "lock.json")
    for sid in ids:
        p = root / "inputs" / f"{sid}.npz"
        assert sha(p) == lock[p.name]
        with np.load(p) as z:
            images = np.concatenate(
                [z[k].reshape(-1, 128, 128, 3) for k in ("query", "bank")]
            )
            sets.extend(visual_sets(images, z, nets, head))
    x = pad_sequence(sets, batch_first=True)
    valid = torch.arange(x.shape[1]) < torch.tensor([len(v) for v in sets])[:, None]
    margins = {}
    for k in ("frozen", "shuffled", "paired"):
        f = (
            home / "visible-reservoir/results" / f"plain{s}-side.pt"
            if k == "frozen"
            else root.parent / "results" / f"{k}-{s}.pt"
        )
        net = net_from(f, "cpu")
        a = vectors(net, (x, valid)).reshape(128, 16, 32)
        margins[k] = squared_margin(
            a[:, :6].reshape(128, 2, 3, 32),
            a[np.arange(128) ^ 1, 6:].reshape(128, 5, 2, 32),
        ).numpy()
    np.savez_compressed(root / f"choices-{s}.npz", ids=ids, **margins)


def summarize(root):
    rng = np.random.default_rng(322001)
    draws = np.concatenate(
        [rng.integers(i * 16, (i + 1) * 16, (10000, 16)) for i in range(4)], 1
    )
    stat = lambda x: describe(x.reshape(64, -1).mean(1), draws)
    summary = {}
    for s in (0, 1):
        with np.load(root / f"choices-{s}.npz") as z:
            raw = {k: outcomes(z[k]) for k in ("frozen", "shuffled", "paired")}
        keys = ("both", "enlarged_five", "added_six")
        arms = {k: {m: stat(v[m]) for m in keys} for k, v in raw.items()}
        effects = {
            k: {m: stat(raw["paired"][m] - raw[k][m]) for m in keys}
            for k in ("frozen", "shuffled")
        }
        by = [{m: stat(raw["paired"][m][:, j]) for m in keys} for j in (0, 1)]
        relative = all(
            v["both"][0] >= 0.05 and v["both"][1] > 0 for v in effects.values()
        ) and all(effects["frozen"][m][1] > -0.05 for m in keys[1:])
        summary[s] = dict(
            arms=arms,
            effects=effects,
            construction=by,
            relative=relative,
            absolute=all(v[1] > 0.75 for g in by for v in g.values()),
        )
    (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        [
            (s, v["arms"]["paired"]["both"], v["relative"], v["absolute"])
            for s, v in summary.items()
        ],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--seed", type=int)
    a = p.parse_args()
    if a.prepare:
        prepare(a.root)
    elif a.seed is not None:
        score(a.root, a.seed)
    else:
        summarize(a.root)
