"""Evaluate shape transfer using reciprocal, independent-camera controls at each quantity."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from cross_movie.lesson import load_data
from learned_contributions.evaluate import draws
from learned_contributions.model import Contributions
from motion_grouping.analyze import describe


def matches(values, query_style, ref_style):
    # [camera, rank, quantity, style]; one independent reciprocal rank block per camera pair.
    query = values[:, :, :, query_style]
    ref = values[np.arange(4) ^ 1, :, :, ref_style]
    exact = (query - ref) ** 2
    by = []
    for n in range(4):
        other = [i for i in (n - 1, n + 1) if 0 <= i < 4]
        d = (query[:, :, n, None] - ref[:, :, other]) ** 2 - exact[:, :, n, None]
        by.append(((d > 0) + 0.5 * (d == 0)).mean(-1))
    return np.stack(by, -1).reshape(2, 2, 8, 4).mean((1, 3)).ravel()


@torch.inference_mode()
def run(root, study):
    rd = draws(2, 8, 351017)
    report = {}
    arm = "paired" if study.name == "learned-contributions" else "supported"
    for s in (0, 1):
        sys = report[s] = {}
        net = Contributions("linear1")
        net.load_state_dict(
            torch.load(
                study / "results" / f"linear1-{arm}-{s}.pt",
                map_location="cpu",
                weights_only=True,
            )
        )
        for k in ("verified", "detected"):
            x, v, _, ids = load_data(root / k, s, "cpu")
            assert len(ids) == 128 and len(set(ids)) == 128
            for mode, z in [("scalar", net(x, v)[..., 0]), ("tally", v.sum(-1))]:
                vals = z.double().numpy().reshape(4, 8, 4, 2)
                sc = {f"{a}_{b}": matches(vals, a, b) for a in (0, 1) for b in (0, 1)}
                cross = 0.5 * (sc["0_1"] + sc["1_0"])
                scores = {key: describe(t, rd) for key, t in sc.items()}
                scores["cross"] = describe(cross, rd)
                scores["cross_loss"] = describe(sc["0_0"] - cross, rd)
                sys[k + "_" + mode] = scores
    eligible = all(
        a["detected_scalar"]["cross_loss"][0] >= 0.05
        and a["detected_scalar"]["cross_loss"][1] > 0
        for a in report.values()
    )
    (root / f"{study.name}.json").write_text(
        json.dumps(dict(systems=report, qualify=eligible), indent=2, allow_nan=False)
        + "\n"
    )
    print("qualify", eligible)
    for s, d in report.items():
        print(
            s, {k: (v["0_0"][0], v["cross"][0], v["cross_loss"]) for k, v in d.items()}
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("study", type=Path)
    run(**vars(p.parse_args()))
