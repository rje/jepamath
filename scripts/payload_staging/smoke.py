"""Compare batched loaded/empty scores to separate old-style triplets on development RGB."""

from pathlib import Path
import numpy as np
import torch
from context_future_train import ContextResidual
from hidden_one_score import score_scene
from jepatrain.model import Encoder, Predictor
from mixed_motion_train import MotionForecast
from payload_confirmation import WINDOWS, score_item

torch.manual_seed(791)
torch.set_num_threads(1)
e, t = (Encoder(img=128, patch=8, dim=64, depth=1, heads=1).eval() for _ in (0, 1))
models = (e, t, Predictor(e, dim=64, depth=1, heads=2).eval())
anchor = ContextResidual(64)
located, rest = (MotionForecast(64, anchor) for _ in range(2))
for h in (located, rest):
    torch.nn.init.normal_(h.local.correction[-1].weight, std=0.03)
with np.load(
    Path("/mnt/data/jepamath/payload-control/payload-pilot/76000000.npz")
) as z:
    got = score_item(z, models, anchor, located, rest)
    data = {"hidden_" + k: z[k] for k in ("hopper", "ring", "box", "alternatives")}
    for site in range(2):
        data["hidden_queries"] = np.stack([z["queries"][1, site], *z["queries"][0]])
        standalone = score_scene(data, "hidden", models, located, anchor, varied=rest)[
            "routed"
        ]
        for win in WINDOWS:
            expected = np.asarray(standalone[win])
            assert np.allclose(got[win][0][site], expected[1 + site], atol=2e-6, rtol=0)
            assert np.allclose(got[win][1][site], expected[0], atol=2e-6, rtol=0)
    for window in ("pre", "still_late"):
        assert np.array_equal(got[window][0], got[window][1])
print(
    "Untrained synthetic networks, development layout. All four queries reproduce their separately scored triplets to 2e-6 across all five windows. Matched controls identical."
)
