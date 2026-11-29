"""Fit-only interface smoke on a single physical training group and random small networks."""

import sys
from pathlib import Path
import numpy as np
import torch
from context_future_train import ContextResidual
from jepatrain.model import Encoder, Predictor
from mixed_motion_train import MotionForecast, grouped_loss
from late_experience_train import freeze_draws
from screen_experience import encode, target_batch
from patch_focus import group_weights

f = Path(sys.argv[1])
torch.manual_seed(100)
enc, tgt = (
    Encoder(img=128, patch=8, dim=64, depth=1, heads=1).eval() for _ in range(2)
)
models = enc, tgt, Predictor(enc, dim=64, depth=1, heads=2).eval()
anchor = ContextResidual(64)
with np.load(f) as z:
    op = encode(z, "open", models, anchor, fit=True)
    hid = encode(z, "hidden", models, anchor, fit=True)
    x = torch.stack([v["features"]["late"][0] for v in (op, hid)])
    g = torch.stack([v["features"]["late"][1] for v in (op, hid)])
    w = torch.from_numpy(
        group_weights(z["open_queries"], z["open_box"], int(f.stem), 0)[0]
    ).repeat(2, 1)
    target = op["visible"][None]
    assert (
        not op["bank"].numel()
        and not hid["bank"].numel()
        and all(not v["features"]["late"][2].any() for v in (op, hid))
    )
    for perm in (None, torch.tensor([[2, 0, 1]])):
        head = MotionForecast(64, anchor)
        label = target_batch(target, perm)
        loss = grouped_loss(head(x, g), label, w)
        loss.backward()
        assert torch.isfinite(loss) and head.global_motion[-1].weight.grad.norm() > 0
a, b, dig = freeze_draws(1024, 100000)
assert a.shape == (100000, 8) and b.shape == (100000, 8, 3)
print(
    "73M-only random-network fit smoke passed for open/opaque intact and reassigned targets, absent candidate bank, frozen weights and both head gradients.",
    dig,
)
