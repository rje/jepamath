"""Score the 2x2 readout study on matched edits and independently held-out lesson films."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from cross_movie.lesson import load_data
from learned_contributions.model import MODES, Contributions, initial
from metric_geometry.score import squared_margin
from motion_grouping.analyze import describe
from quantity_material.analyze import outcomes


def draws(cells, size, seed):
    rng = np.random.default_rng(seed)
    return np.concatenate(
        [rng.integers(c * size, (c + 1) * size, (10000, size)) for c in range(cells)], 1
    )


def measure(h, e, ix, edraw, hdraw):
    h, e = h.double(), e.double()
    a, b, c = h[:, 0][ix].unbind(1)
    delta = (a - c).square().sum(-1) - (a - b).square().sum(-1)
    held = ((delta > 0).float() + 0.5 * (delta == 0)).reshape(256, 64).mean(1)
    m = squared_margin(
        e[:, :6].reshape(128, 2, 3, -1),
        e[np.arange(128) ^ 1, 6:].reshape(128, 5, 2, -1),
    ).numpy()
    rates = {
        k: describe(v.reshape(64, -1).mean(1), edraw)
        for k, v in outcomes(m).items()
        if k in ("both", "added_six", "enlarged_five", "order")
    }
    return m, dict(held=describe(held.numpy(), hdraw), **rates)


@torch.inference_mode()
def run(root):
    common = root.parent / "paired-common"
    edraw, hdraw = draws(4, 16, 302761), draws(4, 64, 321117)
    with np.load(root.parent / "paired-emptying/validation/trials.npz") as z:
        ix, valid_ids = z["indices"], z["ids"]
    archive, systems, triggers = {}, {}, []
    for s in (0, 1):
        fx, fv, _, fit_ids = load_data(common / "fit", s, "cpu")
        x, v, _, hids = load_data(common / "validation", s, "cpu")
        ex, ev, _, ids = load_data(common / "edit", s, "cpu")
        assert np.array_equal(valid_ids, hids) and not set(fit_ids) & set(hids)
        with np.load(root.parent / "paired-starts/choices.npz") as z:
            assert np.array_equal(ids, z["ids"])
            frozen = z[f"{s}_warm_initial"]
        entries = systems[s] = {}
        margins = {"frozen": frozen}
        margins["tally"], entries["tally"] = measure(
            v.sum(-1)[..., None].double(),
            ev.sum(-1)[..., None].double(),
            ix,
            edraw,
            hdraw,
        )
        for name in MODES:
            for lesson in ("initial", "paired", "shuffled"):
                key = f"{name}_{lesson}"
                if lesson == "initial":
                    net = initial(name, fx[:, 0], fv[:, 0])
                else:
                    net = Contributions(name)
                    path = root / "results" / f"{name}-{lesson}-{s}.pt"
                    net.load_state_dict(
                        torch.load(path, weights_only=True, map_location="cpu")
                    )
                margins[key], entries[key] = measure(
                    net(x, v), net(ex, ev), ix, edraw, hdraw
                )
                if name == "linear1":
                    values = (
                        net.proj(net.object_net(x[v]) - net.origin)
                        .flatten()
                        .double()
                        .numpy()
                    )
                    mu, sd = float(values.mean()), float(values.std())
                    entries[key]["region_contribution"] = dict(
                        mean=mu,
                        sd=sd,
                        n=len(values),
                        cv=sd / abs(mu) if mu else None,
                        same_sign=float((np.sign(mu) == np.sign(values)).mean()),
                    )
        effects = {}
        target = outcomes(margins["linear1_paired"])
        for key in ("nonlinear32_paired", "linear1_shuffled", "frozen"):
            ctrl = outcomes(margins[key])
            effects[key] = {
                j: describe((target[j] - ctrl[j]).reshape(64, -1).mean(1), edraw)
                for j in ("both", "enlarged_five", "added_six")
            }
        entries["effects"] = effects
        triggers.append(
            entries["linear1_paired"]["held"][0] > 0.75
            and all(e["both"][0] >= 0.05 and e["both"][1] > 0 for e in effects.values())
            and all(
                effects["frozen"][j][1] > -0.05 for j in ("enlarged_five", "added_six")
            )
        )
        archive.update({f"{s}_{k}": val for k, val in margins.items()})
    result = dict(systems=systems, confirm=all(triggers))
    (root / "summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    np.savez_compressed(root / "choices.npz", ids=ids, **archive)
    print(
        "Confirm:",
        result["confirm"],
        "joint",
        [sys["linear1_paired"]["both"] for sys in systems.values()],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    run(**vars(parser.parse_args()))
