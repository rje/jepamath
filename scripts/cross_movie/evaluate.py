"""Score the held-out transfer relation and paired independently arranged edits."""

import argparse
import json
from pathlib import Path
import numpy as np
import torch
from cross_movie.lesson import MODES, delta, load_data, net_from, raw
from metric_geometry.score import squared_margin
from motion_grouping.analyze import describe
from quantity_material.analyze import outcomes


@torch.inference_mode()
def encode(net, x, v):
    return torch.cat(
        [raw(net, a, b) for a, b in zip(x.split(8), v.split(8), strict=True)]
    ).double()


def run(root, preflight=False):
    rng = np.random.default_rng(302761)
    draw = np.concatenate(
        [rng.integers(i * 16, (i + 1) * 16, (10000, 16)) for i in range(4)], axis=1
    )
    stat = lambda x: describe(x.reshape(64, -1).mean(1), draw)
    res = {}
    for s in (0, 1):
        hx, hv, hs, hi = load_data(root / "data/held", s, "cpu")
        ex, ev, _, ei = load_data(root / "data/edit", s, "cpu")
        assert not set(hi) & set(ei) and len(hi) == len(ei) == 128
        summary = {}
        scores = {}
        margins = {}
        modes = ("frozen",) if preflight else ("frozen", *MODES)
        for mode in modes:
            path = (
                root.parent / "visible-reservoir/results" / f"plain{s}-side.pt"
                if mode == "frozen"
                else root / "results" / f"{mode}-{s}.pt"
            )
            net = net_from(path, "cpu")
            a = encode(net, hx, hv)
            d = delta(a, hs).numpy()
            lengths = np.linalg.norm(d, axis=-1)
            u = d / np.maximum(lengths[:, None], 1e-12)
            ix = np.triu((np.arange(128) // 32)[:, None] != (np.arange(128) // 32), 1)
            similar = (u @ u.T)[ix]
            sort = hs.numpy().reshape(128, 2, 2).argsort(2)
            ordered = np.take_along_axis(
                a.numpy().reshape(128, 2, 2, 32), sort[..., None], axis=2
            )
            src, dst = ordered[:, 0], ordered[:, 1]
            same = ((src - dst) ** 2).sum(-1)
            other = ((src - dst[:, ::-1]) ** 2).sum(-1)
            em = encode(net, ex, ev)
            q = em[:, :6].reshape(128, 2, 3, 32)
            b = em[np.arange(128) ^ 1, 6:].reshape(128, 5, 2, 32)
            m = squared_margin(q, b).numpy()
            if mode == "frozen":
                with np.load(
                    root.parent / "mask-completion/count-transfer" / f"seed-{s}.npz"
                ) as old:
                    assert np.array_equal(
                        ei.astype(str), old["ids"].astype(str)
                    ) and np.array_equal(np.sign(m), np.sign(old["completion"]))
            margins[mode] = m
            scores[mode] = outcomes(m)
            summary[mode] = dict(
                cosine=float(similar.mean()),
                change_norm=float(lengths.mean()),
                held_matching=float(((same < other) + 0.5 * (same == other)).mean()),
                edits={
                    k: stat(scores[mode][k])
                    for k in ("both", "added_six", "enlarged_five", "order")
                },
            )
        res[s] = dict(methods=summary)
        if not preflight:
            np.savez_compressed(root / f"choices-{s}.npz", ids=ei, **margins)
            eff = {
                k: {
                    j: stat(scores["shared"][j] - scores[k][j])
                    for j in ("both", "enlarged_five", "added_six")
                }
                for k in ("frozen", "within", "shuffled")
            }
            passed = (
                all(
                    eff[k]["both"][0] >= 0.05 and eff[k]["both"][1] > 0
                    for k in ("within", "frozen")
                )
                and eff["shuffled"]["both"][0] > 0
                and all(
                    eff["frozen"][m][1] > -0.05 for m in ("enlarged_five", "added_six")
                )
            )
            res[s].update(effects=eff, passed=passed)
        print(
            s,
            [
                (k, round(v["cosine"], 3), round(v["edits"]["both"][0], 3))
                for k, v in summary.items()
            ],
            flush=True,
        )
    (root / ("preflight.json" if preflight else "summary.json")).write_text(
        json.dumps(res, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--preflight", action="store_true")
    run(**vars(p.parse_args()))
