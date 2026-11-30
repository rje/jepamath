"""Score the locked matched translations on native detectors and common-mask grounded heads."""

import argparse, json
from pathlib import Path
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from cross_movie.lesson import load_data
from instance_discovery.detect import match
from inventory_static.model import read
from learned_contributions.model import Contributions
from motion_grouping.analyze import describe
from pixel_detail.completion_data import load_detectors
from pixel_detail.completion_eval import load_head
from pixel_detail.transfer_sets import scene_partitions
from set_comparison.train import region_features


@torch.inference_mode()
def score(root, cell):
    home = root.parent
    folder = root / f"cell-{cell}"
    nets = [load_detectors(home, s) for s in (0, 1)]
    det = [load_head(home / "mask-completion/results", s, "appearance") for s in (0, 1)]
    heads = []
    banks = []
    original = []
    with np.load(home / "grounded-fit/choices.npz") as z:
        ids = z["ids"]
        original = [z[f"{s}_linear1_supported"] for s in (0, 1)]
    for s in (0, 1):
        h = Contributions("linear1")
        h.load_state_dict(
            torch.load(
                home / "grounded-fit/results" / f"linear1-supported-{s}.pt",
                map_location="cpu",
                weights_only=True,
            )
        )
        x, v, _, di = load_data(home / "paired-common/edit", s, "cpu")
        assert np.array_equal(ids, di)
        banks.append(h(x, v).double()[:, 6:, 0].reshape(128, 5, 2))
        heads.append(h)
    data = []
    for r in read(folder / "manifest.json")["rows"]:
        idx = r["idx"]
        owner = (cell + (idx % 32) // 2) % 2
        assert ids[idx] == r["seed"]
        with np.load(folder / r["file"]) as z:
            ims = z["frames"]
            truth = z["truth"]
            feat = [scene_partitions(ims, z, nets[s], det[s]) for s in (0, 1)]
            out = []
            for s in (0, 1):
                grid, regions = feat[s]
                sets = region_features(grid, feat[owner][1])
                x = pad_sequence(sets, batch_first=True)
                v = (
                    torch.arange(x.shape[1])
                    < torch.tensor([len(y) for y in sets])[:, None]
                )
                query = heads[s](x, v).double()
                distance = (
                    (query[:, :, None] - banks[s][idx ^ 1][None]).square().mean(1)
                )
                m = (distance[:, 1] - distance[:, 0]).numpy()
                assert np.sign(m[0]) == np.sign(original[s][idx, r["role"], r["edit"]])
                sign = 1 if r["edit"] == 1 else -1
                out.append(
                    dict(
                        complete=[
                            int(len(p) == len(t) and match(p, t) == len(t))
                            for p, t in zip(regions, truth, strict=True)
                        ],
                        focal=[
                            match(p, t[r["focal"]][None])
                            for p, t in zip(regions, truth, strict=True)
                        ],
                        quantity=((m * sign > 0) + 0.5 * (m == 0)).tolist(),
                        margin=m.tolist(),
                    )
                )
        data.append(dict(**r, system=out))
    (root / f"scores-{cell}.json").write_text(json.dumps(data) + "\n")


def summary(root):
    data = [r for c in range(4) for r in read(root / f"scores-{c}.json")]
    bs = np.array([r["idx"] // 2 for r in data])
    blocks = np.unique(bs)
    rng = np.random.default_rng(355812)
    selections = []
    for c in range(4):
        indices = np.flatnonzero(blocks // 16 == c)
        assert len(indices) > 0
        selections.append(rng.choice(indices, (10000, len(indices))))
    rd = np.concatenate(selections, axis=1)
    res = []
    for s in (0, 1):
        d = {}
        for k in ("complete", "focal", "quantity"):
            vals = np.array([r["system"][s][k] for r in data])
            avg = np.array([vals[bs == b].mean(0) for b in blocks])
            d[k] = dict(
                untouched=describe(avg[:, 0], rd),
                near=describe(avg[:, 1], rd),
                far=describe(avg[:, 2], rd),
                near_minus_untouched=describe(avg[:, 1] - avg[:, 0], rd),
                far_minus_near=describe(avg[:, 2] - avg[:, 1], rd),
            )
        res.append(d)
    qualify = len(blocks) >= 24 and all(
        d["complete"]["far_minus_near"][0] >= 0.10
        and d["complete"]["far_minus_near"][1] > 0
        for d in res
    )
    out = dict(
        images=len(bs),
        blocks=len(blocks),
        layouts=len({r["seed"] for r in data}),
        systems=res,
        qualify=qualify,
    )
    (root / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    print(
        len(bs),
        len(blocks),
        [
            (
                d["complete"]["far_minus_near"],
                d["focal"]["far_minus_near"],
                d["quantity"]["far_minus_near"],
            )
            for d in res
        ],
        qualify,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--cell", type=int)
    a = p.parse_args()
    if a.cell is None:
        summary(a.root)
    else:
        score(a.root, a.cell)
