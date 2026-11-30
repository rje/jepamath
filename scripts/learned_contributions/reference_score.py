"""Trace learned scalar errors through verified regions, edited items and their neighbors."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from cross_movie.lesson import load_data, net_from
from learned_contributions.evaluate import draws
from learned_contributions.model import Contributions
from learned_contributions.support_score import rows, supported
from metric_geometry.score import squared_margin, vectors
from motion_grouping.analyze import describe
from quantity_material.analyze import outcomes


def distribution(a):
    return dict(
        n=a.size,
        mean=float(a.mean()),
        sd=float(a.std()),
        p10=float(np.quantile(a, 0.1)),
        p90=float(np.quantile(a, 0.9)),
    )


@torch.inference_mode()
def run(root, study):
    home = root.parent
    is_raw = study.name == "learned-contributions"
    assert is_raw or study.name == "grounded-fit"
    arms = ("paired",) if is_raw else ("raw", "supported", "matched")
    fit = rows(home / "departure-regions", "fit")
    links = {}
    for c in range(4):
        with np.load(root / f"links-{c}.npz") as z:
            for k in z.files:
                links.setdefault(k, []).append(z[k])
    links = {k: np.concatenate(v) for k, v in links.items()}
    summary, archive = {}, {}
    rd = draws(4, 16, 302761)
    stat = lambda a: describe(a.reshape(64, -1).mean(1), rd)
    for s in (0, 1):
        rx, rv, _, ids = load_data(root / "edit", s, "cpu")
        dx, dv, _, di = load_data(home / "paired-common/edit", s, "cpu")
        fx, fv, _, fi = load_data(home / "paired-common/fit", s, "cpu")
        keep = supported(
            fv, [[(np.array(r["overlap"]).sum(1) > 0).tolist()] for r in fit]
        )
        assert np.array_equal(fi, [r["seed"] for r in fit])
        assert np.array_equal(ids, di) and np.array_equal(ids, links["ids"])
        prev = net_from(home / "paired-emptying/results" / f"paired-{s}.pt", "cpu")
        check = vectors(prev, (rx.flatten(0, 1), rv.flatten(0, 1))).reshape(128, 16, 32)
        with np.load(home / "paired-emptying" / f"bank-embeddings-{s}.npz") as z:
            assert np.array_equal(ids, z["ids"])
            torch.testing.assert_close(
                check, torch.as_tensor(z["reference"]), rtol=1e-5, atol=2e-6
            )
        sys = summary[s] = {}
        for arm in arms:
            net = Contributions("linear1")
            net.load_state_dict(
                torch.load(
                    study / "results" / f"linear1-{arm}-{s}.pt",
                    map_location="cpu",
                    weights_only=True,
                )
            )
            mu = net.proj(net.object_net(fx[keep]) - net.origin).double().mean().item()
            assert abs(mu) > 1e-8
            emb = {"detected": net(dx, dv).double(), "verified": net(rx, rv).double()}
            rates = {}
            raw = {}
            for k, q in emb.items():
                for l, b in emb.items():
                    m = squared_margin(
                        q[:, :6].reshape(128, 2, 3, 1),
                        b[np.arange(128) ^ 1, 6:].reshape(128, 5, 2, 1),
                    ).numpy()
                    if k == l == "detected":
                        with np.load(study / "choices.npz") as z:
                            assert np.array_equal(ids, z["ids"]) and np.array_equal(
                                np.sign(m), np.sign(z[f"{s}_linear1_{arm}"])
                            )
                    archive[f"{s}_{arm}_{k}_{l}"] = m
                    sc = raw[k, l] = outcomes(m)
                    rates[k + "_" + l] = {
                        j: stat(sc[j]) for j in ("both", "enlarged_five", "added_six")
                    }
            old, new = [raw[k, k]["both"] for k in ("detected", "verified")]
            weights = (
                net.proj(net.object_net(rx) - net.origin)[..., 0] * rv
            ).double().numpy() / mu
            stock = emb["verified"][..., 0].numpy() / mu
            np.testing.assert_allclose(weights.sum(-1), stock, rtol=1e-5, atol=2e-5)
            groups = []
            for j in range(2):
                base, grow, add = [weights[:, 3 * j + t] for t in range(3)]
                idx = np.arange(len(base))
                mg, ma = links["matches"][:, j].transpose(1, 0, 2)
                gb = links["grown"][:, j]
                ab = links["new"][:, j]
                item_added = add[idx, ab]
                residents = add[idx[:, None], ma] - base[:, :5]
                changes = grow[idx[:, None], mg] - base[:, :5]
                item_grown = changes[idx, gb]
                neighbors = np.where(np.arange(5) != gb[:, None], changes, 0).sum(1)
                add_total = stock[:, 3 * j + 2] - stock[:, 3 * j]
                grow_total = stock[:, 3 * j + 1] - stock[:, 3 * j]
                np.testing.assert_allclose(
                    item_added + residents.sum(1), add_total, rtol=1e-5, atol=2e-5
                )
                np.testing.assert_allclose(
                    item_grown + neighbors, grow_total, rtol=1e-5, atol=2e-5
                )
                groups.append(
                    {
                        k: distribution(v)
                        for k, v in dict(
                            new_item=item_added,
                            existing_on_add=residents.sum(1),
                            add_total=add_total,
                            grown_item_change=item_grown,
                            neighbors_on_grow=neighbors,
                            grow_total=grow_total,
                        ).items()
                    }
                )
            sys[arm] = dict(
                rates=rates,
                gain=stat(new - old),
                repaired=int(((new == 1) & (old == 0)).sum()),
                old_misses=int((old == 0).sum()),
                lost=int(((old == 1) & (new == 0)).sum()),
                remaining=int((new == 0).sum()),
                groups=groups,
                fit_unit=mu,
            )
    (root / f"{study.name}.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    np.savez_compressed(root / f"{study.name}.npz", ids=ids, **archive)
    for s, d in summary.items():
        for k, a in d.items():
            print(
                s,
                k,
                {key: round(y["both"][0], 3) for key, y in a["rates"].items()},
                "gain",
                a["gain"],
                "parts",
                [
                    {key: round(y["mean"], 3) for key, y in g.items()}
                    for g in a["groups"]
                ],
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("study", type=Path)
    run(**vars(p.parse_args()))
