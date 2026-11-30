"""Test singleton, doubleton and empty transfer in held-out movies without fitting."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from cross_movie.lesson import load_data
from learned_contributions.evaluate import draws
from learned_contributions.model import Contributions
from learned_contributions.reference_score import distribution
from learned_contributions.support_score import rows, supported
from motion_grouping.analyze import describe


def scores(emb, rd):
    states = np.array([2, 1, 0])
    size, rem = divmod(len(emb), 4)
    if rem or size < 5:
        raise ValueError("Need four equal camera blocks with at least five movies each")
    idx = np.arange(len(emb))
    donors = ((idx // size + 1) % 4 * size)[:, None] + (
        idx[:, None] % size + np.arange(5)
    ) % size

    def accuracy(dist):
        closest = dist == dist.min(-1, keepdims=True)
        hits = closest[:, np.arange(3), np.arange(3)] / closest.sum(-1)
        return dict(
            sequence=describe(hits.prod(1), rd),
            **{str(n): describe(hits[:, j], rd) for j, n in enumerate(states)},
        )

    abs_dist = (emb[:, :, None] - states[None, None, :]) ** 2
    bank_dist = ((emb[:, :, None, None] - emb[donors][:, None, :, :]) ** 2).mean(2)
    unrestricted = (np.abs(emb - states) < 0.5).all(1)
    return dict(
        absolute=accuracy(abs_dist),
        bank=accuracy(bank_dist),
        within_half_unit=describe(unrestricted.astype(float), rd),
        values=[distribution(y) for y in emb.T],
    )


@torch.inference_mode()
def run(root, study):
    home = root.parent
    fit = rows(home / "departure-regions", "fit")
    result = {}
    rd = draws(4, 48, 350211)
    for s in (0, 1):
        fx, fv, _, fi = load_data(home / "paired-common/fit", s, "cpu")
        assert np.array_equal(fi, [r["seed"] for r in fit])
        supported_fit = supported(
            fv, [[(np.asarray(r["overlap"]).sum(1) > 0).tolist()] for r in fit]
        )
        arm = "paired" if study.name == "learned-contributions" else "supported"
        net = Contributions("linear1")
        net.load_state_dict(
            torch.load(
                study / "results" / f"linear1-{arm}-{s}.pt",
                map_location="cpu",
                weights_only=True,
            )
        )
        mu = float(
            net.proj(net.object_net(fx[supported_fit]) - net.origin).double().mean()
        )
        assert abs(mu) > 1e-8
        result[s] = sys = {}
        for k in ("verified", "detected"):
            x, v, _, ids = load_data(root / k, s, "cpu")
            assert len(ids) == 192 and not set(ids) & set(fi)
            emb = net(x, v)[..., 0].double().numpy() / mu
            sys[k] = scores(emb, rd)
            sys["tally_" + k] = scores(v.sum(-1).double().numpy(), rd)
            if k == "verified":
                assert (
                    sys["tally_verified"]["absolute"]["sequence"][0] == 1
                    and (v.sum(-1).numpy() == np.array([2, 1, 0])).all()
                )
                w = (
                    net.proj(net.object_net(x) - net.origin)[..., 0].double().numpy()
                    / mu
                )
                sys["same_resident_shift"] = distribution(w[:, 1, 0] - w[:, 0, 1])
                sys["singles"] = distribution(w[:, 1, 0])
    (root / f"{study.name}.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    for s, d in result.items():
        print(
            s,
            {
                k: [v[a]["sequence"] for a in ("absolute", "bank")]
                for k, v in d.items()
                if "bank" in v
            },
            d["same_resident_shift"],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("study", type=Path)
    run(**vars(p.parse_args()))
