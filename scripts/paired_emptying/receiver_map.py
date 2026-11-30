"""Estimate cross-encoder coordinates on shared observed regions, then test frozen heads."""

import argparse, json
from pathlib import Path
import numpy as np
import torch
from cross_movie.lesson import load_data, net_from
from cross_movie.evaluate import encode
from metric_geometry.score import squared_margin
from quantity_material.analyze import outcomes
from motion_grouping.analyze import describe
from set_comparison.train import Comparator


def solve(x, y):
    mx = x.mean(0)
    my = y.mean(0)
    a = x - mx
    b = y - my
    gram = a.T @ a
    ridge = 1e-4 * gram.trace() / gram.shape[0]
    return mx, np.linalg.solve(gram + ridge * np.eye(gram.shape[0]), a.T @ b), my


def convert(x, v, w):
    a = x.numpy().astype(np.float64)
    out = np.zeros_like(x.numpy())
    out[v.numpy()] = ((a[v.numpy()] - w[0]) @ w[1] + w[2]).astype(np.float32)
    return torch.from_numpy(out)


def run(root):
    home = root.parent
    study = home / "paired-emptying"
    data = {
        k: [load_data(root / k, s, "cpu") for s in (0, 1)]
        for k in ("fit", "validation", "edit")
    }
    for group in data.values():
        assert torch.equal(group[0][1], group[1][1]) and np.array_equal(
            group[0][3], group[1][3]
        )
    split = [set(v[0][3]) for v in data.values()]
    assert len(set.union(*split)) == sum(map(len, split))
    fit = [x[v].numpy().astype(np.float64) for x, v, _, _ in data["fit"]]
    with np.load(study / "validation/trials.npz") as z:
        assert np.array_equal(data["validation"][0][3], z["ids"])
        ix = z["indices"]
    rng = np.random.default_rng(302761)
    draw = np.concatenate(
        [rng.integers(i * 16, (i + 1) * 16, (10000, 16)) for i in range(4)], 1
    )
    stat = lambda x: describe(x.reshape(64, -1).mean(1), draw)
    feature = {}
    scores = {}
    margins = {}
    with torch.inference_mode():
        for target in (0, 1):
            other = 1 - target
            w = solve(fit[other], fit[target])
            name = f"to{target}"
            feature[name] = {}
            mapped = {}
            for k, z in data.items():
                x, valid, _, _ = z[other]
                y = z[target][0]
                xx = convert(x, valid, w)
                diff = (xx[valid] - y[valid]).double()
                err = float(
                    diff.square().sum().sqrt()
                    / torch.tensor(y[valid].numpy() - w[2]).square().sum().sqrt()
                )
                feature[name][k] = err
                mapped[k] = xx
            checks = {}
            net = net_from(study / "results" / f"paired-{target}.pt", "cpu")
            for label, head, replace in [
                ("paired_native", net, False),
                ("paired_transported", net, True),
                (
                    "side_native",
                    net_from(
                        home / "visible-reservoir/results" / f"plain{target}-side.pt",
                        "cpu",
                    ),
                    False,
                ),
            ]:

                def emb(k):
                    x, v, _, _ = data[k][target]
                    return encode(head, mapped[k] if replace else x, v)

                he = emb("validation").numpy()[:, 0]
                q, p, n = he[ix].transpose(1, 0, 2)
                hm = ((q - n) ** 2).sum(-1) - ((q - p) ** 2).sum(-1)
                em = emb("edit")
                m = squared_margin(
                    em[:, :6].reshape(128, 2, 3, 32),
                    em[np.arange(128) ^ 1, 6:].reshape(128, 5, 2, 32),
                ).numpy()
                checks[label] = (hm, m)
                margins[f"{target}_{label}"] = m
                scores[f"{target}_{label}"] = dict(
                    held=float(((hm > 0) + 0.5 * (hm == 0)).mean()),
                    edits={
                        j: stat(outcomes(m)[j])
                        for j in ("both", "added_six", "enlarged_five", "order")
                    },
                )
            orig = checks["paired_native"]
            pred = checks["paired_transported"]
            feature[name]["held_sign_agreement"] = float(
                (np.sign(orig[0]) == np.sign(pred[0])).mean()
            )
            feature[name]["edit_sign_agreement"] = float(
                (np.sign(orig[1]) == np.sign(pred[1])).mean()
            )
            feature[name]["held_pass"] = (
                feature[name]["validation"] < 0.05
                and feature[name]["held_sign_agreement"] >= 0.99
            )
            for i in (334401, 334402):
                torch.manual_seed(i)
                initial = Comparator("sum").eval()
                x, v, _, _ = data["edit"][target]
                e = encode(initial, x, v)
                m = squared_margin(
                    e[:, :6].reshape(128, 2, 3, 32),
                    e[np.arange(128) ^ 1, 6:].reshape(128, 5, 2, 32),
                ).numpy()
                x, v, _, _ = data["validation"][target]
                h = encode(initial, x, v).numpy()[:, 0]
                q, p, n = h[ix].transpose(1, 0, 2)
                d = ((q - n) ** 2).sum(-1) - ((q - p) ** 2).sum(-1)
                scores[f"{target}_untrained_{i}"] = dict(
                    held=float(((d > 0) + 0.5 * (d == 0)).mean()),
                    edits={
                        j: stat(outcomes(m)[j])
                        for j in ("both", "added_six", "enlarged_five", "order")
                    },
                )
    (root / "transport.json").write_text(
        json.dumps(dict(features=feature, scores=scores), indent=2, allow_nan=False)
        + "\n"
    )
    np.savez_compressed(root / "transport-choices.npz", **margins)
    print(feature, flush=True)
    print({k: round(v["edits"]["both"][0], 3) for k, v in scores.items()}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    run(**vars(p.parse_args()))
