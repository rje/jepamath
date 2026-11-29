"""Synthetic whole-layout phase gates and concealed-window checks, without checkpoints or scenes."""

from copy import deepcopy

import numpy as np
from hidden_one_score import windows
from prepare_phase import ordinary_gate
from screened_confirmation.phase_protocol import ORDINARY_CONDITIONS


def exercise():
    # Route labels match candidates on every synthetic example.
    distances = np.broadcast_to(1 - np.eye(3), (256, 3, 3)).tolist()
    one = [1.0] * 3
    summary = dict(
        visible=dict(site_by_route=[one, one]),
        movie=dict(site_by_route=[one, one], incoming=one, return_correct=one),
    )
    stamp = "fixture"
    scores = dict(stamp=stamp, scenes={})
    for phase in ("early", "late"):
        scores["scenes"][phase] = {
            light: dict(movie=distances, visible=distances)
            for light in ("lit", "unshadowed")
        }
    report = dict(
        stamp=stamp,
        parent="plain0",
        steps=100000,
        ordinary_visible_pass=True,
        criteria={
            k: dict(site=True, revealed=True, incoming=True, **{"return": True})
            for k in ORDINARY_CONDITIONS
        },
        by_method={"varied": dict.fromkeys(ORDINARY_CONDITIONS, summary)},
        mechanism_pass=False,
        early_retention_pass=False,
    )
    assert ordinary_gate(scores, report, "plain0", stamp) == dict.fromkeys(
        ORDINARY_CONDITIONS, True
    )
    bad = deepcopy(scores)
    bad["scenes"]["late"]["lit"]["movie"] = np.zeros((256, 3, 3)).tolist()
    for original, altered in (
        (bad, report),
        (scores, {**report, "ordinary_visible_pass": False}),
        (scores, {**report, "steps": 30000}),
        (scores, {**report, "stamp": "wrong"}),
    ):
        try:
            ordinary_gate(original, altered, "plain0", stamp)
        except ValueError:
            continue
        raise AssertionError("Invalid 69M gate was accepted")
    q = np.arange(3 * 32).reshape(3, 32, 1, 1, 1)
    views = dict(windows(q, True))
    assert np.array_equal(views["late"], q[:, 7:27])
    assert np.array_equal(views["still_late"], np.repeat(q[:, 26:27], 20, axis=1))
    assert np.array_equal(views["carry_then_covered"][:, :10], q[:, 7:17])
    assert (views["carry_then_covered"][:, 10:] == q[0, 26]).all()
    print(
        "A replicated absolute pass succeeds despite failed secondary gates. Inconsistent scores, failed eligibility, wrong milestone/stamp fail closed. The original late/current/carry controls match."
    )


if __name__ == "__main__":
    exercise()
