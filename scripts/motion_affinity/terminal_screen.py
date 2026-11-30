"""Freeze the fitting units and check the development screen for small stocks."""

import argparse
from pathlib import Path
import json, numpy as np, torch
from motion_affinity.score import collect
from cross_movie.lesson import load_data
from learned_contributions.model import Contributions
from learned_contributions.support_score import rows, supported
from learned_contributions.evaluate import draws
from learned_contributions.terminal_score import scores


def run(root):
    home = root.parent
    fit = rows(home / "departure-regions", "fit")
    a = collect(home / "motion-affinity/scored", "terminal")
    sc = {}
    cal = {}
    for s in (0, 1):
        fx, v, _, ids = load_data(home / "paired-common/fit", s, "cpu")
        assert np.array_equal(ids, [r["seed"] for r in fit])
        keep = supported(
            v, [[(np.asarray(r["overlap"]).sum(1) > 0).tolist()] for r in fit]
        )
        h = Contributions("linear1")
        h.load_state_dict(
            torch.load(
                home / "grounded-fit/results" / f"linear1-supported-{s}.pt",
                weights_only=True,
            )
        )
        with torch.no_grad():
            mu = h.proj(h.object_net(fx[keep]) - h.origin).double().mean().item()
        cal[s] = mu
        sc[s] = scores(a[f"{s}_visual"][..., 0] / mu, draws(4, 48, 350211))
    print(
        [
            (s, d["absolute"]["sequence"], d["bank"]["sequence"], d["within_half_unit"])
            for s, d in sc.items()
        ]
    )
    out = dict(
        systems=sc,
        units=cal,
        eligible=all(
            min(d["absolute"]["sequence"][1], d["bank"]["sequence"][1]) > 0.9
            for d in sc.values()
        ),
    )
    (root / "screen.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root)
