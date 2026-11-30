"""Cross measured and constant regional contributions on query and reference images."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from cross_movie.lesson import load_data
from learned_contributions.evaluate import draws
from learned_contributions.model import Contributions
from learned_contributions.support_score import rows, supported
from metric_geometry.score import squared_margin
from motion_grouping.analyze import describe
from quantity_material.analyze import outcomes


@torch.inference_mode()
def run(root):
    home = root.parent
    fit, edit = [rows(home / "departure-regions", k) for k in ("fit", "edit")]
    rd = draws(4, 16, 302761)
    stat = lambda a: describe(a.reshape(64, -1).mean(1), rd)
    reports, choices = {}, {}
    for s in (0, 1):
        x, v, _, ids = load_data(home / "paired-common/fit", s, "cpu")
        ex, ev, _, ei = load_data(home / "paired-common/edit", s, "cpu")
        assert np.array_equal(ids, [r["seed"] for r in fit]) and np.array_equal(
            ei, [r["seed"] for r in edit]
        )
        keep = supported(
            v, [[(np.asarray(r["overlap"]).sum(1) > 0).tolist()] for r in fit]
        )
        ek = supported(ev, [r["support"] for r in edit])
        net = Contributions("linear1")
        net.load_state_dict(
            torch.load(
                root / "results" / f"linear1-paired-{s}.pt",
                map_location="cpu",
                weights_only=True,
            )
        )
        mu = net.proj(net.object_net(x[keep]) - net.origin).double().mean().item()
        assert abs(mu) > 1e-8
        # In these common units the constant head has exactly integral values, including ties.
        stock = {
            "learned": net(ex, ev).double() / mu,
            "unit": ev.sum(-1, keepdim=True).double(),
        }
        scores = {}
        for query, q in stock.items():
            for bank, b in stock.items():
                key = query + "_" + bank
                m = squared_margin(
                    q[:, :6].reshape(128, 2, 3, 1),
                    b[np.arange(128) ^ 1, 6:].reshape(128, 5, 2, 1),
                ).numpy()
                choices[f"{s}_{key}"] = m
                scores[key] = outcomes(m)
                if query == bank:
                    name = "linear1_paired" if query == "learned" else "tally"
                    with np.load(root / "choices.npz") as z:
                        assert np.array_equal(ei, z["ids"]) and np.array_equal(
                            np.sign(m), np.sign(z[f"{s}_{name}"])
                        )
        effects = {}
        rates = {
            k: {j: stat(d[j]) for j in ("both", "enlarged_five", "added_six")}
            for k, d in scores.items()
        }
        base, q, b, all_unit = [
            scores[k]["both"]
            for k in ("learned_learned", "unit_learned", "learned_unit", "unit_unit")
        ]
        for k, d in [
            ("query_only", q - base),
            ("bank_only", b - base),
            ("interaction", all_unit - q - b + base),
            ("query_average", 0.5 * (q - base + all_unit - b)),
            ("bank_average", 0.5 * (b - base + all_unit - q)),
        ]:
            effects[k] = stat(d)
        vals = net.proj(net.object_net(ex) - net.origin)[..., 0].double() / mu
        variation = {}
        for c in (0, 1):
            for t, n in ((0, 5), (2, 6)):
                j = 3 * c + t
                ok = (ev[:, j].sum(1) == n) & (ek[:, j].sum(1) == n)
                weights = vals[ok, j][ek[ok, j]].reshape(-1, n).numpy()
                observed = float(np.var(weights.sum(1)))
                independent = float(n * np.var(weights))
                variation[f"{c}_{n}"] = dict(
                    images=len(weights),
                    observed=observed,
                    independent=independent,
                    ratio=observed / independent,
                )
        reports[s] = dict(
            fit_unit=mu, rates=rates, effects=effects, variation=variation
        )
    (root / "transfer-trace.json").write_text(
        json.dumps(reports, indent=2, allow_nan=False) + "\n"
    )
    np.savez_compressed(root / "transfer-trace.npz", ids=ei, **choices)
    for s, d in reports.items():
        print(
            s,
            {k: round(v["both"][0], 3) for k, v in d["rates"].items()},
            d["effects"],
            {k: round(v["ratio"], 2) for k, v in d["variation"].items()},
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    run(**vars(p.parse_args()))
