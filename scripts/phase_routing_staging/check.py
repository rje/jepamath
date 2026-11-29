"""Check threshold, masking, integer arithmetic, individual routing, and control windows."""

import numpy as np
from phase_routing import moving
from phase_coverage import both_windows


def main():
    frames = np.zeros((4, 20, 128, 128, 3), dtype=np.uint8)
    hopper = np.zeros((128, 128), dtype=bool)
    hopper[0, 0] = True
    frames[:, 19, 0, 0] = 255
    frames[0, 19, 1, 1] = 10
    frames[1, 18, 1, 1, 2] = 11
    frames[2, 17, 2, 4, 1] = 255
    frames[3, 16, 1, 1] = 255
    assert list(moving(frames, hopper)) == [False, True, True, False]
    full = np.random.default_rng(17).integers(
        0, 256, (3, 32, 128, 128, 3), dtype=np.uint8
    )
    for key, w in both_windows(full):
        assert (
            moving(w, hopper).all()
            if "still" not in key
            else not moving(w, hopper).any()
        )
    print(
        "Exact RGB threshold, two adjacent intervals, negative deltas, hopper exclusion, independent routing, and static controls verified."
    )


if __name__ == "__main__":
    main()


def forecast_identity():
    import torch
    from unittest.mock import patch
    from context_future_train import ContextResidual
    from mixed_motion_train import MotionForecast
    from phase_routing import score_one

    torch.manual_seed(4)
    h = 32
    anchor = ContextResidual(h).eval()
    heads = {k: MotionForecast(h, anchor).eval() for k in ("located", "varied")}
    for head in heads.values():
        torch.nn.init.normal_(head.local.correction[-1].weight, std=0.02)
    q = np.zeros((3, 32, 128, 128, 3), dtype=np.uint8)
    q[1, 15, 2, 2, 1] = 17
    q[2, 25, 1, 2, 2] = 18

    def fake_scene(z, prefix, *args, windows, compare_candidates):
        bank = torch.randn(12, 4, h)
        compare_candidates(torch.randn(3, 4, h), bank)
        for name, frames in windows(q):
            compare_candidates(torch.randn(3, 4, h), bank)

    fake = {"lit_hopper": np.zeros((128, 128), dtype=bool)}
    with patch("phase_routing.scene", fake_scene):
        scores, flags = score_one(fake, "lit", (), anchor, heads)
    assert flags["early"]["movie"] == [False, True, False]
    assert flags["late"]["movie"] == [False, False, True]
    for phase in ("early", "late"):
        for mode in ("movie", "still", "pre"):
            result = np.where(
                np.asarray(flags[phase][mode])[:, None],
                scores["located"][phase][mode],
                scores["varied"][phase][mode],
            )
            assert np.array_equal(scores["routed"][phase][mode], result)
    print(
        "Distinct synthetic trained heads route separate queries within one history group, before bank scoring."
    )


if __name__ == "__main__":
    forecast_identity()
