"""Test canonical masking, model compatibility and registered gates on older development data."""

from pathlib import Path
import numpy as np
import torch
from payload_history import (
    HistoryCorrection,
    history_grids,
    masked_images,
    canonical_fill,
)
from context_future_train import ContextResidual
from mixed_motion_train import MotionForecast
from jepatrain.model import Encoder, Predictor
from history_confirmation.common import canonical
from history_confirmation.score import score_item
from history_confirmation.rules import analyze_history, PAYLOAD_WINDOWS

torch.manual_seed(82)
enc, tgt = (
    Encoder(img=128, patch=8, dim=64, depth=1, heads=1).eval() for _ in range(2)
)
models = (enc, tgt, Predictor(enc, dim=64, depth=1, heads=2).eval())
anchor = ContextResidual(64)
mover = MotionForecast(64, anchor)
rest = MotionForecast(64, anchor)
corr = {k: HistoryCorrection(64).eval() for k in ("intact", "permuted")}
cases = (
    (
        "payload",
        next(Path("/mnt/data/jepamath/payload-control/payload-pilot").rglob("*.npz")),
    ),
    ("open", next(Path("/mnt/data/jepamath/hidden-one/dev").rglob("*.npz"))),
    ("opaque", next(Path("/mnt/data/jepamath/hidden-one/dev").rglob("*.npz"))),
)
for stage, source in cases:
    prefix = {"payload": "", "open": "open_", "opaque": "hidden_"}[stage]
    with np.load(source) as z:
        data = {name: z[name] for name in z.files}
    clean, fill = canonical(data, prefix)
    assert np.array_equal(
        canonical_fill(data[prefix + "queries"], data[prefix + "ring"]), fill
    )
    for key in ("queries", "alternatives"):
        assert np.array_equal(
            clean[prefix + key],
            masked_images(data[prefix + key], data[prefix + "hopper"], fill),
        )
    result = score_item(data, stage, models, anchor, mover, rest, corr, history_grids)
    assert result["intact"] == result["permuted"] == result["starting"]
    hopper = data[prefix + "hopper"]
    data[prefix + "queries"][..., -4:, :, :, :][..., hopper, :] = 13
    data[prefix + "alternatives"][..., hopper, :] = 233
    same = score_item(data, stage, models, anchor, mover, rest, corr, history_grids)
    assert result == same
    print(
        stage,
        "zero correction matches all windows; perturbing only the revealed and candidate hopper pixels leaves all distances invariant",
    )
ids = list(range(256))
fixed = [[[0, 1, 1], [0, 1, 1]], [[0, 1, 1], [0, 1, 1]]]
right = [[[1, 0, 2], [1, 2, 0]], [[0, 1, 1], [0, 1, 1]]]
rows = [
    dict(
        seed=i,
        **{
            m: {
                w: right if w == "visible" or w == "late" and m == "intact" else fixed
                for w in PAYLOAD_WINDOWS
            }
            for m in ("intact", "permuted", "starting")
        },
    )
    for i in ids
]
test = analyze_history(rows, "payload", ids)
assert test["intact_absolute"] and test["attribution_pass"]
for row in rows:
    row["permuted"]["late"] = right
test = analyze_history(rows, "payload", ids)
assert test["intact_absolute"] and not test["attribution_pass"]
print("Paired 82M true-minus-shuffled gain closes independently of the absolute gate")
