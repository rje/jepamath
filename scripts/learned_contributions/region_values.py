"""Locate the signed, learned per-region contributions using later departures only for analysis."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from cross_movie.lesson import load_data
from learned_contributions.model import Contributions, initial
from learned_contributions.support_score import rows, supported


def moments(x, scale):
    x = x.detach().double().numpy().flatten()
    return dict(
        n=len(x),
        mean=float(x.mean()),
        std=float(x.std()),
        relative_mean=float(x.mean() / scale) if scale else None,
    )


@torch.inference_mode()
def run(root):
    home = root.parent
    held = rows(home / "departure-regions", "validation")
    edit = rows(home / "departure-regions", "edit")
    out = {}
    for s in (0, 1):
        fx, fv, _, _ = load_data(home / "paired-common/fit", s, "cpu")
        x, v, _, ids = load_data(home / "paired-common/validation", s, "cpu")
        ex, ev, _, eids = load_data(home / "paired-common/edit", s, "cpu")
        assert np.array_equal(ids, [r["seed"] for r in held])
        assert np.array_equal(eids, [r["seed"] for r in edit])
        k = supported(
            v, [[(np.asarray(r["overlap"]).sum(1) > 0).tolist()] for r in held]
        )
        ek = supported(ev, [r["support"] for r in edit])
        sys = out[s] = {}
        for arm in ("initial", "shuffled", "paired"):
            net = initial("linear1", fx[:, 0], fv[:, 0])
            if arm != "initial":
                net.load_state_dict(
                    torch.load(
                        root / "results" / f"linear1-{arm}-{s}.pt",
                        weights_only=True,
                        map_location="cpu",
                    )
                )
            vals = net.proj(net.object_net(x) - net.origin)[..., 0]
            edit_vals = net.proj(net.object_net(ex) - net.origin)[..., 0]
            mu = float(vals[k].double().mean())
            row = sys[arm] = dict(
                held_supported=moments(vals[k], mu),
                held_background=moments(vals[v & ~k], mu),
                edit_supported=moments(edit_vals[ek], mu),
                edit_background=moments(edit_vals[ev & ~ek], mu),
            )
            row["queries"] = [
                [
                    moments(edit_vals[:, 3 * j + t][ek[:, 3 * j + t]], mu)
                    for t in (0, 1, 2)
                ]
                for j in (0, 1)
            ]
            torch.testing.assert_close(
                (edit_vals * ev).sum(-1), net(ex, ev)[..., 0], rtol=1e-4, atol=2e-6
            )
    (root / "region-values.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    run(**vars(p.parse_args()))
