"""CPU comparisons of phase windows, score distances, schedule and unchanged fit targets."""

import argparse
import json
from pathlib import Path
import numpy as np
import torch
from mixed_motion_train import extract, ContextResidual, MotionForecast, inputs
from phase_coverage import both_windows, combine_phases, phase_offsets
from jepatrain.model import Encoder, Predictor
from jepatrain.placement_eval import scene


def check(path):
    torch.manual_seed(315)
    enc, tgt = (
        Encoder(img=128, patch=8, dim=64, depth=1, heads=1).eval() for _ in range(2)
    )
    models = enc, tgt, Predictor(enc, dim=64, depth=1, heads=2).eval()
    anchor = ContextResidual(64).eval()
    torch.nn.init.normal_(anchor.correction[-1].weight, std=0.05)
    adapter = MotionForecast(64, anchor).eval()
    torch.nn.init.normal_(adapter.global_motion[-1].weight, std=0.02)
    with np.load(path) as z, torch.inference_mode():
        row = {"family": "ordinary"}
        d = extract(z, row, "lit", models, anchor, False, True)
        early = extract(z, row, "lit", models, anchor, False)
        same = lambda x, y: all(torch.equal(a, b) for a, b in zip(x, y, strict=True))
        assert all(
            same(d["inputs"][mode], early["inputs"][mode])
            for mode in ("movie", "still", "pre")
        )
        actual = dict(both_windows(z["lit_queries"]))
        assert np.array_equal(actual["late_movie"], z["lit_queries"][:, 7:27])
        assert np.array_equal(
            actual["late_still"], np.repeat(z["lit_queries"][:, 26:27], 20, axis=1)
        )
        fits = extract(z, row, "lit", models, anchor, True, True)
        assert torch.equal(fits["visible"], fits["late"]["visible"])
        assert torch.equal(d["visible"], d["late"]["visible"]) and torch.equal(
            d["bank"], d["late"]["bank"]
        )
        assert same(d["inputs"]["pre"], d["late"]["inputs"]["pre"])

        def windows(q):
            yield "movie", q[:, 7:27]
            yield "still", np.repeat(q[:, 26:27], 20, axis=1)
            yield "pre", q[:, np.arange(20) % 4]

        reps = {}
        keys = iter(("visible", "movie", "still", "pre"))

        def collect(rep, bank):
            reps[next(keys)] = rep
            reps["bank"] = bank
            return []

        scene(z, "lit_", *models, False, windows=windows, compare_candidates=collect)
        for mode in ("movie", "still", "pre"):
            expected = inputs(reps, anchor, mode)
            assert same(d["late"]["inputs"][mode], expected)
            a = adapter(*expected)
            b = adapter(*d["late"]["inputs"][mode])
            assert torch.equal(
                (a[:, None] - reps["bank"][None]).abs().mean(-1).mean(-1),
                (b[:, None] - d["late"]["bank"][None]).abs().mean(-1).mean(-1),
            )
    n = 12
    x = torch.randn(n, 3, 2, 12)
    g = torch.randn(n, 3, 3)
    yl = torch.randn_like(x)
    gl = torch.randn_like(g)
    v = {"x": x, "g": g}
    combine_phases(v, list(zip(yl, gl)))
    offset = phase_offsets(50, n, "cpu")
    assert (
        torch.equal(offset, phase_offsets(50, n, "cpu"))
        and ((offset != 0).sum(1) == 8).all()
    )
    ix = torch.randint(n, (50, 16))
    assert torch.equal(
        v["x"][ix + offset],
        torch.where((offset > 0)[:, :, None, None, None], yl[ix], x[ix]),
    )
    assert torch.equal(
        v["g"][ix + offset], torch.where((offset > 0)[:, :, None, None], gl[ix], g[ix])
    )
    print(
        "Early inputs match the previous pipeline bitwise. Late forecast inputs and candidate distances match independent natural-window inference. The two phases share the same pre-action, true-future targets and candidate banks. Exactly 8/16 original group draws select late features at every tested varied ordinary update."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("movie", type=Path)
    check(p.parse_args().movie)
