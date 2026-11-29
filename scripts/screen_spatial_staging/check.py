"""Check the frozen spatial and routed predictors on synthetic histories only."""

from unittest.mock import patch
import numpy as np
import torch
from phase_routing import bank_distance
from context_future_train import ContextResidual
from mixed_motion_train import MotionForecast
from spatial_motion import SpatialCorrection
from screen_spatial import score


def check():
    torch.manual_seed(12)
    q = np.zeros((3, 32, 128, 128, 3), dtype=np.uint8)
    q[1, 15, 1, 1, 0] = 240
    box = np.zeros((16, 16), dtype=bool)
    box[3:5, 4:6] = True
    z = {"hidden_hopper": np.zeros((128, 128), dtype=bool), "hidden_box": box}

    def fake(z, pref, *models, windows, compare_candidates):
        bank = torch.randn(12, 4, 32)
        compare_candidates(torch.randn(3, 4, 32), bank)
        for _, fr in windows(q):
            compare_candidates(torch.randn(3, 4, 32), bank)

    anchor = ContextResidual(32)
    heads = {k: MotionForecast(32, anchor) for k in ("located", "varied")}
    correction = SpatialCorrection(32)
    torch.nn.init.normal_(correction.output.weight)
    with patch("screen_spatial.scene", fake):
        s = score(z, "hidden", [], anchor, heads, correction)
    assert s["routes"]["early"] == [False, True, False]
    for k, r in s["routes"].items():
        a, b = np.array(s["aligned"][k]), np.array(s["routed"][k])
        assert np.array_equal(a[~np.array(r)], b[~np.array(r)])
        if k == "early":
            assert not np.array_equal(a[1], b[1])
    assert set(s["routed"]) == {
        "visible",
        "pre",
        "early",
        "late",
        "still_early",
        "still_late",
        "carry_then_covered",
    }
    print(
        "A moving synthetic query changes; every resting row stays equal, including repeated and carry-then-covered controls."
    )


if __name__ == "__main__":
    check()
