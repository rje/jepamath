"""Tensor-only test. No model checkpoint or rendered image is loaded."""

import torch
from hidden_one_score import score_windows
from mixed_motion_train import inputs, MotionForecast
from context_future_train import ContextResidual

torch.manual_seed(17)
d = 64
base = ContextResidual(d)
adapter = MotionForecast(d, base)
torch.nn.init.normal_(adapter.global_motion[-1].weight, std=0.015)
reps = {
    k: torch.randn(3, 7, d)
    for k in (
        "visible",
        "pre",
        "early",
        "still_early",
        "late",
        "still_late",
        "carry_then_covered",
    )
}
keys = list(reps)
with torch.inference_mode():
    actual = score_windows(keys, reps, adapter, base, {}, lambda y: y)
    for k in keys[1:]:
        mode = "pre" if k == "pre" else ("still" if k.startswith("still_") else "movie")
        static = (
            "pre"
            if k == "pre"
            else ("still_early" if k in ("early", "still_early") else "still_late")
        )
        args, global_motion = inputs(
            {"movie": reps[k], "still": reps[static], "pre": reps["pre"]}, base, mode
        )
        expected = adapter(args, global_motion)
        assert torch.equal(actual[k], expected), k
print(
    "All six synthetic representation windows reproduce the mixed training feature and inference path exactly."
)
