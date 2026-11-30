"""Factor independently measured query and donor region partitions in a frozen comparator."""

import argparse, json
from pathlib import Path
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from appearance.frames import view
from cross_movie.lesson import net_from
from instance_discovery.detect import frame_grid, match
from inventory_static.model import read, sha
from metric_geometry.score import squared_margin, vectors
from motion_grouping.analyze import describe
from palette_transfer.components import masks
from pixel_detail.completion_data import load_detectors
from pixel_detail.completion_eval import load_head
from pixel_detail.completion_six import completed_regions
from pixel_detail.local_contrast import contrast_channels
from quantity_material.analyze import outcomes
from set_comparison.train import region_features


@torch.inference_mode()
def extract(root, s):
    home = root.parent
    src = home / "conservation-confirm/trace-input"
    rows = sorted(read(src / "rows.json"))
    lock = read(Path("scripts/visible_reservoir/edit-lock.json"))
    assert all(sha(src / k) == v for k, v in lock.items())
    ids = [r[-1] for r in rows]
    assert len(set(ids)) == 128
    enc, det, heads = load_detectors(home, s)
    complete = load_head(home / "mask-completion/results", s, "appearance")
    feats = {"model": [], "reference": []}
    matchrows = []
    for sid in ids:
        with np.load(src / f"{sid}.npz") as z:
            imgs = np.concatenate(
                [z[k].reshape(-1, 128, 128, 3) for k in ("query", "bank")]
            )
            grid = frame_grid(view(imgs, "gray"), z, enc)
            base = det(grid)
            ch = contrast_channels(imgs, z, "cpu")
            keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
            p = {k: h(base, ch, k).sigmoid()[:, 0].numpy() for k, h in heads.items()}
            reference = [
                masks(v, False)
                for v in ((abs(imgs.astype(np.int16) - z["empty"]).max(-1) > 10) & keep)
            ]
            assert [len(y) for y in reference] == [5, 5, 6] * 2 + [5, 6] * 5
            model = []
            for i, im in enumerate(imgs):
                n, r = [
                    masks((p[k][i] >= 0.5) & keep, True) for k in ("neutral", "rgb")
                ]
                model.append(
                    completed_regions(
                        im, keep, p["rgb"][i], n, r, {"appearance": complete}
                    )["appearance"]
                )
            matchrows.append(
                [(len(m), match(m, t)) for m, t in zip(model, reference, strict=True)]
            )
            for k, parts in (("model", model), ("reference", reference)):
                feats[k].extend(region_features(grid, parts))
    valid = {}
    x = {}
    for k, v in feats.items():
        x[k] = pad_sequence(v, batch_first=True)
        valid[k] = (
            torch.arange(x[k].shape[1]) < torch.tensor([len(y) for y in v])[:, None]
        )
    raw = {}
    for name in ("frozen", "paired"):
        path = (
            home / "visible-reservoir/results" / f"plain{s}-side.pt"
            if name == "frozen"
            else root / "results" / f"paired-{s}.pt"
        )
        net = net_from(path, "cpu")
        e = {k: vectors(net, (v, valid[k])).reshape(128, 16, 32) for k, v in x.items()}
        if name == "paired":
            np.savez_compressed(
                root / f"bank-embeddings-{s}.npz",
                ids=ids,
                **{k: t.numpy() for k, t in e.items()},
            )
        for qsrc in feats:
            for bsrc in feats:
                raw[f"{name}_{qsrc}_{bsrc}"] = squared_margin(
                    e[qsrc][:, :6].reshape(128, 2, 3, 32),
                    e[bsrc][np.arange(128) ^ 1, 6:].reshape(128, 5, 2, 32),
                ).numpy()
        with np.load(root / f"edit-choices-{s}.npz") as z:
            assert np.array_equal(
                np.array(ids).astype(str), z["ids"].astype(str)
            ) and np.allclose(raw[f"{name}_model_model"], z[name], atol=1e-6)
            assert np.array_equal(np.sign(raw[f"{name}_model_model"]), np.sign(z[name]))
    with np.load(home / "mask-completion/count-transfer" / f"seed-{s}.npz") as z:
        assert np.array_equal(matchrows, z["completion_masks"])
    np.savez_compressed(
        root / f"source-trace-{s}.npz", ids=ids, matches=matchrows, **raw
    )


def analyze(root):
    r = np.random.default_rng(302761)
    dd = np.concatenate(
        [r.integers(i * 16, (i + 1) * 16, (10000, 16)) for i in range(4)], 1
    )
    stat = lambda x: describe(x.reshape(64, -1).mean(1), dd)
    report = {}
    cache = []
    for s in (0, 1):
        with np.load(root / f"source-trace-{s}.npz") as z:
            scores = {k: outcomes(z[k]) for k in z.files if k not in ("ids", "matches")}
            cache.append(scores)
            target = np.array([5, 5, 6] * 2 + [5, 6] * 5)
            correct = (z["matches"] == target[None, :, None]).all(-1)
            q = correct[:, :6].reshape(128, 2, 3)[:, :, 1:].all(-1)
            b = correct[np.arange(128) ^ 1, 6:].all(-1)[:, None]
            allok = q & b
            res = {}
            for k, v in scores.items():
                base = scores[k.split("_")[0] + "_model_model"]
                res[k] = dict(
                    accuracy={
                        m: stat(v[m])
                        for m in ("both", "enlarged_five", "added_six", "order")
                    },
                    gain={
                        m: stat(v[m] - base[m])
                        for m in ("both", "enlarged_five", "added_six")
                    },
                    complete_partition_pairs=int(allok.sum()),
                    joint_on_complete=float(v["both"][allok].mean()),
                    joint_on_other=float(v["both"][~allok].mean()),
                )
            report[s] = res
            print(
                s,
                [
                    (k, round(v["accuracy"]["both"][0], 3))
                    for k, v in res.items()
                    if k.startswith("paired")
                ],
                flush=True,
            )
    gap = {k: stat(cache[0][k]["both"] - cache[1][k]["both"]) for k in cache[0]}
    (root / "source-trace.json").write_text(
        json.dumps(dict(seeds=report, seed_gap=gap), indent=2) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--seed", type=int)
    a = p.parse_args()
    if a.seed is None:
        analyze(a.root)
    else:
        extract(a.root, a.seed)
