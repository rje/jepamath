"""Check composite identity on a known development scene and two-stage synthetic gates."""

from pathlib import Path
import numpy as np
import torch
from context_future_train import ContextResidual
from hidden_one_score import score_scene
from jepatrain.model import Encoder, Predictor
from mixed_motion_train import MotionForecast
from postlanding_rules import analyze, verify_block, verify_checkpoint, ARMS

torch.manual_seed(81)
enc, tgt = (Encoder(img=128, patch=8, dim=64, depth=1, heads=1).eval() for _ in (0, 1))
models = enc, tgt, Predictor(enc, dim=64, depth=1, heads=2).eval()
anchor = ContextResidual(64)
mover = MotionForecast(64, anchor)
rests = {arm: MotionForecast(64, anchor) for arm in ARMS}
for net in [mover, *rests.values()]:
    torch.nn.init.normal_(net.local.correction[-1].weight, std=0.03)
    torch.nn.init.normal_(net.global_motion[-1].weight, std=0.02)
with np.load(next(Path("/mnt/data/jepamath/hidden-one/dev").rglob("*.npz"))) as item:
    for region in ("open", "hidden"):
        combined = score_scene(item, region, models, mover, anchor, rest_heads=rests)
        for method, net in rests.items():
            independent = score_scene(item, region, models, mover, anchor, net)
            assert combined[method] == independent["routed"]
            assert combined["routes"] == independent["routes"]
print(
    "All three composites exactly reproduced independent routed scores in every known-development window."
)
ids = list(range(256))
correct = (1.0 - np.eye(3)).tolist()
flat = [[0.15, 0.4, 0.5]] * 3
windows = (
    "visible",
    "pre",
    "early",
    "still_early",
    "late",
    "still_late",
    "carry_then_covered",
)
rows = [
    dict(
        seed=i,
        **{
            name: {
                mode: (
                    correct
                    if mode == "visible" or (name == "intact" and mode == "late")
                    else flat
                )
                for mode in windows
            }
            for name in ARMS
        },
    )
    for i in ids
]
assert analyze(rows, "open", ids)["intact_absolute"]
v = analyze(rows, "opaque", ids)
assert v["intact_absolute"] and v["attribution_pass"]
for row in rows:
    row["intact"]["late"] = flat
assert not analyze(rows, "open", ids)["intact_absolute"]
v = analyze(rows, "opaque", ids)
assert not v["intact_absolute"] and not v["attribution_pass"]
for fn, args in [
    (
        verify_checkpoint,
        (
            {
                "parent": "plain0",
                "treatment": "permuted",
                "step": 100000,
                "stamp": "ok",
            },
            "plain0",
            "intact",
            "ok",
        ),
    ),
    (
        verify_block,
        (
            {"parent": "plain0", "stage": "open", "proof": "current", "rows": rows},
            "current",
            "plain0",
            "opaque",
            ids,
        ),
    ),
]:
    try:
        fn(*args)
    except ValueError:
        pass
    else:
        raise AssertionError("Wrong identity accepted")
print(
    "Synthetic open pass and miss, distinct opaque absolute and gain gates, wrong epoch-arm/stage guards verified."
)
