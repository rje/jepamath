"""Evaluate models trained on supported regions with the ordinary image detector at test."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from cross_movie.lesson import load_data
from learned_contributions.evaluate import draws, measure
from learned_contributions.model import Contributions
from learned_contributions.support_score import rows, supported
from motion_grouping.analyze import describe
from quantity_material.analyze import outcomes


@torch.inference_mode()
def run(root):
    home = root.parent
    reports, choices, qualified = {}, {}, []
    edraw, hdraw = draws(4, 16, 302761), draws(4, 64, 321117)
    with np.load(home / "paired-emptying/validation/trials.npz") as z:
        hids, ix = z["ids"], z["indices"]
    held = rows(home / "departure-regions", "validation")
    assert np.array_equal(hids, [r["seed"] for r in held])
    flags = [[(np.array(r["overlap"]).sum(1) > 0).tolist()] for r in held]
    for s in (0, 1):
        x, v, _, ids = load_data(home / "paired-common/validation", s, "cpu")
        ex, ev, _, eids = load_data(home / "paired-common/edit", s, "cpu")
        assert np.array_equal(hids, ids)
        keep = supported(v, flags)
        with np.load(home / "paired-starts/choices.npz") as z:
            assert np.array_equal(eids, z["ids"])
            margins = {"frozen": z[f"{s}_warm_initial"]}
        report = reports[s] = {}
        for name in ("linear1", "nonlinear32"):
            for arm in ("raw", "supported", "matched", "shuffled"):
                net = Contributions(name)
                net.load_state_dict(
                    torch.load(
                        root / "results" / f"{name}-{arm}-{s}.pt",
                        map_location="cpu",
                        weights_only=True,
                    )
                )
                key = name + "_" + arm
                e = net(ex, ev).double()
                m, stat = measure(net(x, v).double(), e, ix, edraw, hdraw)
                a, b, c = net(x, keep).double()[:, 0][ix].unbind(1)
                d = (a - c).square().sum(-1) - (a - b).square().sum(-1)
                hh = ((d > 0).float() + 0.5 * (d == 0)).reshape(256, 64).mean(1).numpy()
                stat["held_supported"] = describe(hh, hdraw)
                if name == "linear1":
                    con = (
                        net.proj(net.object_net(x[v]) - net.origin)
                        .flatten()
                        .double()
                        .numpy()
                    )
                    stat["contribution"] = {}
                    for label, sel in [
                        ("supported", keep[v].numpy()),
                        ("background", (~keep)[v].numpy()),
                    ]:
                        y = con[sel]
                        stat["contribution"][label] = dict(
                            n=len(y),
                            mean=float(y.mean()),
                            std=float(y.std()),
                            same_sign=float((np.sign(y) == np.sign(y.mean())).mean()),
                        )
                margins[key] = m
                report[key] = stat
        primary = outcomes(margins["linear1_supported"])
        effects = {}
        for ctrl in ("frozen", "linear1_raw", "linear1_shuffled", "linear1_matched"):
            comp = outcomes(margins[ctrl])
            effects[ctrl] = {
                j: describe((primary[j] - comp[j]).reshape(64, -1).mean(1), edraw)
                for j in ("both", "enlarged_five", "added_six")
            }
        report["effects"] = effects
        qualified.append(
            report["linear1_supported"]["held_supported"][0] >= 0.90
            and all(
                effects[c]["both"][0] >= 0.05 and effects[c]["both"][1] > 0
                for c in ("frozen", "linear1_raw", "linear1_shuffled")
            )
            and all(
                effects["frozen"][k][1] > -0.05 for k in ("enlarged_five", "added_six")
            )
        )
        choices.update({f"{s}_{k}": v for k, v in margins.items()})
    (root / "summary.json").write_text(
        json.dumps(
            dict(systems=reports, confirm=all(qualified)), indent=2, allow_nan=False
        )
        + "\n"
    )
    np.savez_compressed(root / "choices.npz", ids=eids, **choices)
    print([r["linear1_supported"]["both"] for r in reports.values()], all(qualified))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    run(**vars(p.parse_args()))
